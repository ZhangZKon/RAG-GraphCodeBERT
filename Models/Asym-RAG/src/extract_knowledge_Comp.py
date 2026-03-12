import json
import os
import sys
import argparse
import re
import unicodedata

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import utils.llm_client as llm_client
from tqdm import tqdm
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import List, Dict, Any
import time
from functools import wraps
from sentence_transformers import SentenceTransformer

MODEL_CLIENT = None
output_lock = threading.Lock()
file_lock = threading.Lock()

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file_name", type=str, required=True)
    parser.add_argument("--output_file_name", type=str, required=True)
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument(
        '--model_settings',
        type=str,
        default=None,
        help='Model settings in key=value;key=value format'
    )
    parser.add_argument(
        '--thread_pool_size',
        type=int,
        default=5,
        help="Thread pool size for parallel processing"
    )
    parser.add_argument(
        '--retry_time',
        type=int,
        default=5,
        help="Number of retries on API failure"
    )
    parser.add_argument(
        '--resume',
        action='store_true',
        help='Resume from checkpoint'
    )
    parser.add_argument(
        '--save_interval',
        type=int,
        default=100,  
        help="Save progress every N items"
    )
    args = parser.parse_args()
    args.model_settings = llm_client.parse_kv_string_to_dict(args.model_settings)
    if args.model_settings is None:
        args.model_settings = {}
        # 强制设为 0，追求极致的确定性
    args.model_settings['temperature'] = 0.0 
    args.model_settings['top_p'] = 1.0 
    
    return args


def generate_extract_prompt(sample_id, bug_type, sample_description, modified_lines, 
                            code_before_change, code_after_change):
    readable_bug_type = bug_type.replace("_", " ").title() if bug_type else "Unknown Defect"

    # bugType硬规则：这些类型的fix本身就是改方法名，必须保留
    KEEP_METHOD_NAME_TYPES = {
        "DIFFERENT_METHOD_SAME_ARGS",
        "CHANGE_IDENTIFIER",
        "CHANGE_CALLER_IN_FUNCTION_CALL",
        "OVERLOAD_METHOD_MORE_ARGS",
        "OVERLOAD_METHOD_DELETED_ARGS",
        "SWAP_ARGUMENTS",
    }
    normalized_bug_type = bug_type.upper() if bug_type else ""
    should_keep_method_name = normalized_bug_type in KEEP_METHOD_NAME_TYPES

    if should_keep_method_name:
        method_abstraction_rule = (
            "- ⚠️ EXCEPTION FOR THIS BUG TYPE: Keep method/function names "
            "EXACTLY AS-IS in fix_code_template. "
            "DO NOT replace method names with [METHOD]. "
            "The fix itself IS the method name change "
            "(e.g., write getUserHeight([VAR]) NOT [METHOD]([VAR]))"
        )
        example1_str = """\
Example 1 (Wrong Method Name - keep method name AS-IS):
{
    "vulnerability_behavior": {
        "preconditions_for_vulnerability": "Wrong method called on object",
        "trigger_condition": "Method returns incorrect result",
        "specific_code_behavior_causing_vulnerability": "Incorrect API produces wrong output"
    },
    "solution": "Replace with correct method name",
    "fix_code_template": "[VAR].getUserHeight([VAR])"
}
⚠️ Note: getUserHeight is kept AS-IS, NOT written as [METHOD]."""
    else:
        method_abstraction_rule = "- `[METHOD]` for function/method calls"
        example1_str = """\
Example 1 (Null Pointer):
{
    "vulnerability_behavior": {
        "preconditions_for_vulnerability": "Object reference potentially null",
        "trigger_condition": "Method invocation on object",
        "specific_code_behavior_causing_vulnerability": "Dereferencing null pointer causes crash"
    },
    "solution": "Add null check",
    "fix_code_template": "if ([VAR] != null) { [VAR].[METHOD](); }"
}"""

    # 基础上下文
    prefix_str = f"""This is a Java code snippet from a defect-repair dataset (ID: {sample_id}).

Code BEFORE change:
'''
{code_before_change}
'''
The defect/change is described as follows:
{sample_description}
"""

    # Purpose Prompt
    purpose_prompt = f"""{prefix_str}
What is the purpose of the function in the above code snippet? \
Please summarize the answer in one sentence with following format: Function purpose: \"\"
"""

    # Function Prompt
    function_prompt = f"""{prefix_str}
Please summarize the functions of the above code snippet in the list format without other \
explanation: \"The functions of the code snippet are: 1. 2. 3.\"
"""

    # Analysis Prompt
    if isinstance(modified_lines, dict):
        formatted_diff = ""
        if modified_lines.get("deleted"):
            formatted_diff += "Deleted:\n" + "\n".join([f"- {line}" for line in modified_lines["deleted"]]) + "\n"
        if modified_lines.get("added"):
            formatted_diff += "Added:\n" + "\n".join([f"+ {line}" for line in modified_lines["added"]])
    else:
        formatted_diff = str(modified_lines)

    analysis_prompt = f"""{prefix_str}
The labeled defect type for this code is: "{readable_bug_type}".
The correct way to fix/improve it is by modifying the code:\n'''\n{formatted_diff}\n'''\n.
"""
    if code_after_change and code_after_change.strip() != code_before_change.strip():
        analysis_prompt += f"""The code after modification is as follows:\n'''\n{code_after_change}\n'''\n"""

    analysis_prompt += f"""
Please analyze the modification:
1. Explain specifically why the "{readable_bug_type}" defect occurred in the original code.
2. How does the modification above fix this specific defect?
"""

    # Knowledge Extraction Prompt
    knowledge_extraction_prompt = f"""
Based on the above analysis, extract the defect knowledge in the EXACT format below.

**CORE RULES:**
1. **Conciseness:** Telegram style (No "the", "is", "a"). Key verbs/nouns only.
2. **Abstraction:** In `fix_code_template`, replace specific names with placeholders:
   - `[VAR]` (variables/fields)
   - `[TYPE]` (class/type names)
   - `[CONST]` (literal constants)
   - `[EXPR]` (expressions/arguments)
   - {method_abstraction_rule}
3. **Format:** `fix_code_template` must be a ONE-LINE abstract code pattern showing the FIX.
4. **Length Limits:** Strictly follow word limits for each field.

Output ONLY the JSON below (no markdown, no explanation):
{{
    "vulnerability_behavior": {{
        "preconditions_for_vulnerability": "Max 5 words",
        "trigger_condition": "Max 8 words",
        "specific_code_behavior_causing_vulnerability": "Max 10 words"
    }},
    "solution": "Max 7 words",
    "fix_code_template": "Abstract code pattern"
}}

**EXAMPLES (Follow these strictly):**

{example1_str}

Example 2 (Resource Leak):
{{
    "vulnerability_behavior": {{
        "preconditions_for_vulnerability": "Resource opened but not closed",
        "trigger_condition": "Exception during operation",
        "specific_code_behavior_causing_vulnerability": "Execution skips close() call"
    }},
    "solution": "Close in finally block",
    "fix_code_template": "try {{ [CODE] }} finally {{ [VAR].close(); }}"
}}

Example 3 (Missing Throws):
{{
    "vulnerability_behavior": {{
        "preconditions_for_vulnerability": "Method calls checked exception",
        "trigger_condition": "Signature lacks throws declaration",
        "specific_code_behavior_causing_vulnerability": "Compilation fails due to unhandled exception"
    }},
    "solution": "Add throws declaration",
    "fix_code_template": "public [TYPE] [METHOD]() throws [TYPE]"
}}

Output ONLY the JSON:
"""

    return purpose_prompt, function_prompt, analysis_prompt, knowledge_extraction_prompt


def parse_json_robust(text: str) -> dict:
    """
    鲁棒的JSON解析（增强版）:
    1. 尝试直接解析
    2. 提取JSON代码块
    3. 修复常见JSON格式错误
    4. 提取关键字段手动构造
    """
    import json
    import re
    
    # 方法1: 直接解析
    try:
        return json.loads(text)
    except:
        pass
    
    # 方法2: 提取代码块中的JSON
    try:
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        return json.loads(text.strip())
    except:
        pass
    
    # 方法3: 提取 vulnerability_behavior 后的内容
    try:
        if "vulnerability_behavior" in text:
            start_idx = text.find('"vulnerability_behavior"')
            text = "{" + text[start_idx:]
            # 去除末尾可能的残缺部分
            text = text.rstrip() + '"}}'
        return json.loads(text)
    except:
        pass
    
    # 方法4: 修复常见错误（缺失引号、逗号等）
    try:
        # 补全缺失的引号
        text = re.sub(r':\s*([A-Za-z][^,}\]"]*)', r': "\1"', text)
        # 移除尾部逗号
        text = re.sub(r',\s*}', '}', text)
        text = re.sub(r',\s*]', ']', text)
        return json.loads(text)
    except:
        pass
    
    # 方法5: 正则提取关键字段（最后兜底）
    try:
        print("  ⚠️ JSON解析失败，尝试手动提取字段...")
        
        def extract_field(pattern, text):
            match = re.search(pattern, text, re.DOTALL)
            return match.group(1).strip().strip('"').strip(',') if match else ""
        
        preconditions = extract_field(
            r'"preconditions_for_vulnerability"\s*:\s*"([^"]*)"', text
        )
        trigger = extract_field(
            r'"trigger_condition"\s*:\s*"([^"]*)"', text
        )
        behavior = extract_field(
            r'"specific_code_behavior_causing_vulnerability"\s*:\s*"([^"]*)"', text
        )
        solution = extract_field(
            r'"solution"\s*:\s*"([^"]*)"', text
        )
        
        # 如果至少提取到2个字段，就认为成功
        extracted = {
            "vulnerability_behavior": {
                "preconditions_for_vulnerability": preconditions or "Unable to extract",
                "trigger_condition": trigger or "Unable to extract",
                "specific_code_behavior_causing_vulnerability": behavior or "Unable to extract"
            },
            "solution": solution or "Unable to extract"
        }
        
        valid_fields = sum(1 for v in [preconditions, trigger, behavior, solution] if v)
        if valid_fields >= 2:
            print(f"  ✓ 手动提取成功 ({valid_fields}/4 字段)")
            return extracted
    except Exception as e:
        print(f"  ✗ 手动提取也失败: {e}")
    
    # 所有方法都失败，抛出异常
    raise ValueError(f"无法解析JSON，原始文本前200字符:\n{text[:200]}")


def generate_with_retry(prompt, settings, retry_time=5):
    """
    带重试的生成函数
    """
    last_exception = None
    for attempt in range(retry_time):
        try:
            # 确保格式正确
            if isinstance(prompt, str):
                messages = [{"role": "user", "content": prompt}]
            else:
                messages = prompt
            
            return MODEL_CLIENT.generate_text(messages, settings)
        except Exception as e:
            last_exception = e
            if attempt < retry_time - 1:
                print(f"  ⚠ Attempt {attempt + 1}/{retry_time} failed: {str(e)[:100]}")
                time.sleep(2.0 ** attempt)  # 指数退避
            continue
    raise last_exception


def extract_knowledge(args, item, output_data: List[Dict[str, Any]]) -> None:
    """
    提取单个样本的知识（带完整兜底机制）
    """
    item_id = item.get("id", "UNKNOWN")
    
    try:
        # 生成四个提示词
        purpose_prompt, function_prompt, analysis_prompt, knowledge_extraction_prompt = \
            generate_extract_prompt(
                item["cve_id"], 
                item["bugType"],
                item["cve_description"], 
                item["function_modified_lines"], 
                item["code_before_change"], 
                item["code_after_change"]
            )

        # 1-3. 提取 Purpose, Function, Analysis（原代码保持不变）
        purpose_prompt_dict = llm_client.generate_simple_prompt(purpose_prompt)
        purpose_output = generate_with_retry(purpose_prompt_dict, args.model_settings, args.retry_time)
        
        function_prompt_dict = llm_client.generate_simple_prompt(function_prompt)
        function_output = generate_with_retry(function_prompt_dict, args.model_settings, args.retry_time)
        
        messages = llm_client.generate_simple_prompt(analysis_prompt)
        analysis_output = generate_with_retry(messages, args.model_settings, args.retry_time)
        
        # 4. 提取抽象知识（加强错误处理）
        messages.append({"role": "assistant", "content": analysis_output})
        messages.append({"role": "user", "content": knowledge_extraction_prompt})
        
        try:
            knowledge_extraction_output = generate_with_retry(
                messages, args.model_settings, args.retry_time
            )
            parsed_knowledge = parse_json_robust(knowledge_extraction_output)
            
        except Exception as json_error:
            print(f"  ⚠️ Item {item_id}: JSON解析失败，使用默认值")
            print(f"     错误: {str(json_error)[:100]}")
            
            # 🔧 兜底策略：使用默认值继续
            parsed_knowledge = {
                "vulnerability_behavior": {
                    "preconditions_for_vulnerability": "Extraction failed",
                    "trigger_condition": "Extraction failed",
                    "specific_code_behavior_causing_vulnerability": "Extraction failed"
                },
                "solution": "Extraction failed"
            }
        
        # 5. 清洗和验证数据
        purpose_clean = clean_text(
            llm_client.extract_LLM_response_by_prefix(
                purpose_output, "Function purpose:"
            )
        ) or "No purpose extracted"  # 👈 添加默认值
        
        function_clean = clean_text(
            llm_client.extract_LLM_response_by_prefix(
                function_output, "The functions of the code snippet are:"
            )
        ) or "No function extracted"
        
        analysis_clean = clean_text(analysis_output) or "No analysis"
        
        # 处理 vulnerability_behavior（加强验证）
        vul = parsed_knowledge.get("vulnerability_behavior", {})
        if not isinstance(vul, dict):
            print(f"  ⚠️ Item {item_id}: vulnerability_behavior 格式错误，使用默认值")
            vul = {
                "preconditions_for_vulnerability": "Invalid format",
                "trigger_condition": "Invalid format",
                "specific_code_behavior_causing_vulnerability": "Invalid format"
            }
        
        # 清洗和抽象
        vul_clean = {
            "preconditions_for_vulnerability": abstract_code_identifiers(
                clean_text(vul.get("preconditions_for_vulnerability", ""))
            ) or "Unknown",
            "trigger_condition": abstract_code_identifiers(
                clean_text(vul.get("trigger_condition", ""))
            ) or "Unknown",
            "specific_code_behavior_causing_vulnerability": abstract_code_identifiers(
                clean_text(vul.get("specific_code_behavior_causing_vulnerability", ""))
            ) or "Unknown"
        }
        
        # 长度截断
        MAX_LENS = {
            "preconditions_for_vulnerability": 55,
            "trigger_condition": 60,
            "specific_code_behavior_causing_vulnerability": 70
        }
        for key, max_len in MAX_LENS.items():
            if len(vul_clean[key]) > max_len:
                vul_clean[key] = vul_clean[key][:max_len-3] + "..."
                print(f"  ℹ️ Item {item_id}: 截断 {key} 到 {max_len} 字符")
        
        solution_clean = clean_text(
            parsed_knowledge.get("solution", "")
        ) or "No solution"
        
        if len(solution_clean) > 36:
            solution_clean = solution_clean[:33] + "..."

        # 6. 构造输出（原代码保持不变）
        output_dict = {
            "vulnerability_behavior": vul_clean,
            "solution": solution_clean,
            "fix_code_template": parsed_knowledge.get("fix_code_template", ""),
            "GPT_analysis": analysis_clean,
            "GPT_purpose": purpose_clean,
            "GPT_function": function_clean,
            "CVE_id": item["cve_id"],
            "id": item["id"],
            "code_before_change": item["code_before_change"],
            "code_after_change": item["code_after_change"],
            "modified_lines": item["function_modified_lines"],
            "bugType": item.get("bugType", "UNKNOWN"),
            "preconditions_for_vulnerability": vul_clean["preconditions_for_vulnerability"],
            "trigger_condition": vul_clean["trigger_condition"],
            "specific_code_behavior_causing_vulnerability": vul_clean["specific_code_behavior_causing_vulnerability"],
            "_extraction_status": "success"  # 👈 添加状态标记
        }
        
        # 7. 保存
        with output_lock:
            output_data.append(output_dict)
            
            if len(output_data) % args.save_interval == 0:
                save_checkpoint(args.output_file_name, output_data)
                
    except Exception as e:
        # 🔧 最终兜底：记录错误但不中断
        print(f"❌ Item {item_id}: 处理失败 - {str(e)[:150]}")
        
        # 🆕 添加失败样本的占位记录（可选）
        if args.save_failed_items:  # 需要在参数中添加这个选项
            with output_lock:
                output_data.append({
                    "id": item.get("id", "UNKNOWN"),
                    "CVE_id": item.get("cve_id", "UNKNOWN"),
                    "_extraction_status": "failed",
                    "_error_message": str(e)[:200]
                })

def save_checkpoint(output_file_name: str, output_data: List[Dict]):
    """
    保存检查点 (线程安全)
    """
    with file_lock:
        output_path = f"output/knowledge/{output_file_name}"
        temp_path = output_path + ".tmp"
        
        try:
            # 先写临时文件
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(output_data, f, indent=2, ensure_ascii=False)
            
            # 原子性重命名
            os.replace(temp_path, output_path)
            print(f"✓ 已保存 {len(output_data)} 条记录")
        except Exception as e:
            print(f"⚠ 保存失败: {e}")
            if os.path.exists(temp_path):
                os.remove(temp_path)


def process_item(args, item, output_data, resume_set):
    """
    处理单个样本 (线程安全)
    """
    if item["id"] not in resume_set:
        extract_knowledge(args, item, output_data)


def clean_text(text: str):
    if not text:
        return text

    # ---------- 0. 统一化 ----------
    # 把所有 unicode 字符转为兼容形式，如全角转半角
    text = unicodedata.normalize("NFKC", text)

    # ---------- 1. 去除 emoji ----------
    emoji_pattern = re.compile(
        "[" 
        "\U0001F600-\U0001F64F"  # emoticons
        "\U0001F300-\U0001F5FF"  # symbols & pictographs
        "\U0001F680-\U0001F6FF"  # transport & map symbols
        "\U0001F1E0-\U0001F1FF"  # flags
        "\U00002700-\U000027BF"  # dingbats
        "\U0001F900-\U0001F9FF"  # Supplemental Symbols
        "]+", 
        flags=re.UNICODE
    )
    text = emoji_pattern.sub("", text)

    # ---------- 2. 删除 markdown & UI 噪音 ----------
    text = re.sub(r"`{1,3}", "", text)   # 删除 ``` 或 ` 之类
    text = re.sub(r"[*_~#>•■◆★●→←▼▲]+", "", text)

    # ---------- 3. 删除 LLM meta 输出 ----------
    # 会误导知识库的非内容性噪音
    meta_patterns = [
        r"(?i)^note:.*",
        r"(?i)^conclusion:.*",
        r"(?i)^summary:.*",
        r"(?i)^warning:.*",
        r"(?i)^observation:.*",
        r"(?i)^overall:.*",
        r"(?i)^in summary.*",
        r"(?i)^analysis:.*"
    ]
    for mp in meta_patterns:
        text = re.sub(mp, "", text)

    # ---------- 4. 白名单过滤（核心） ----------
    # 只保留：英文字母、数字、常见标点、代码符号、空白字符
    # 故意非常宽松，以免误删 < <= != 等代码符号
    text = re.sub(r"[^a-zA-Z0-9\s\.,;:\?!\(\)\{\}\[\]<>\/=\-\+\*&\|%_\"\'`]", "", text)

    # ---------- 5. 删除超长空白 ----------
    text = re.sub(r"\s+", " ", text).strip()

    return text

def abstract_code_identifiers(text: str) -> str:
    """后处理：抽象代码标识符"""
    if not text:
        return text
    
    # 替换方法调用 someMethod() → [METHOD]
    text = re.sub(r'\b[a-z][a-zA-Z0-9]*\(\)', '[METHOD]', text)
    
    # 替换类型名 ArrayList → [TYPE]
    text = re.sub(r'\b[A-Z][a-z]+[A-Z][a-zA-Z0-9]*\b', '[TYPE]', text)
    
    # 合并重复占位符
    text = re.sub(r'(\[METHOD\]\s*)+', '[METHOD] ', text)
    text = re.sub(r'(\[TYPE\]\s*)+', '[TYPE] ', text)
    
    return text.strip()

def extract_knowledge_pipeline(args):
    """
    主流程:
    1. 初始化LLM客户端
    2. 加载数据
    3. 恢复检查点 (如果指定)
    4. 多线程提取知识
    5. 最终保存
    """
    global MODEL_CLIENT
    
    # 初始化LLM
    MODEL_CLIENT = llm_client.get_llm_client(args.model_name)
    print(f"✓ 使用模型: {MODEL_CLIENT.model_name}")
    
    # 加载输入数据
    input_path = f"data/train/{args.input_file_name}"
    print(f"📂 加载数据: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"✓ 加载 {len(data)} 个样本")
    
    # 恢复检查点
    output_data = []
    resume_set = set()
    
    if args.resume:
        checkpoint_path = f"output/knowledge/{args.output_file_name}"
        if os.path.exists(checkpoint_path):
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                output_data = json.load(f)
                resume_set = set([item["id"] for item in output_data])
            print(f"✓ 恢复 {len(output_data)} 条已处理记录")
    
    # 多线程提取
    print(f"🚀 开始提取 (线程数: {args.thread_pool_size})")
    os.makedirs("output/knowledge", exist_ok=True)
    
    with ThreadPoolExecutor(max_workers=args.thread_pool_size) as executor:
        list(tqdm(
            executor.map(
                lambda item: process_item(args, item, output_data, resume_set),
                data
            ),
            total=len(data),
            desc="提取知识"
        ))
    
    # 最终保存
    save_checkpoint(args.output_file_name, output_data)
    print(f"🎉 完成! 共提取 {len(output_data)} 条知识")
    
        # 👇 ===== 在这里添加 bugType 索引构建 ===== 
    print("\n🔨 构建 bugType 索引...")
    from collections import defaultdict
    
    bugtype_counts = defaultdict(int)
    for item in output_data:
        bug_type = item.get("bugType", "UNKNOWN")
        bugtype_counts[bug_type] += 1

    print(f"✅ 共 {len(bugtype_counts)} 个 bugType:")
    for bug_type, count in sorted(bugtype_counts.items(), key=lambda x: x[1], reverse=True)[:5]:
        print(f"   {bug_type}: {count} 条")

    if "UNKNOWN" in bugtype_counts:
        print(f"⚠️ 警告: {bugtype_counts['UNKNOWN']} 条样本缺少 bugType 字段")
    # ===== 索引构建结束 ===== 👆
    
    # 🔍 验证关键字段
    validate_output(output_data)

    # 👇 ===== 完全替换原代码 ===== 
    print("\n🔧 计算CodeBERT向量（与下游检索对齐）...")
    print(f"   模型: microsoft/codebert-base")
    print(f"   编码字段: code_before_change")

    # ✅ 使用与下游相同的模型
    code_embedder = SentenceTransformer('microsoft/codebert-base')
    expected_dim = code_embedder.get_sentence_embedding_dimension()
    print(f"   向量维度: {expected_dim}D")

    # ✅ 只保留 retrieval_embedding 字段（下游唯一读取的字段）
    for item in tqdm(output_data, desc="编码知识库"):
        # 对 code_before_change 编码（与下游查询的bug_code类型一致）
        code_text = item.get('code_before_change', '')
        
        if not code_text or not code_text.strip():
            # 空代码用零向量
            item['retrieval_embedding'] = [0.0] * expected_dim
            print(f"⚠️ Item {item.get('id', 'UNKNOWN')}: 代码为空，使用零向量")
        else:
            item['retrieval_embedding'] = code_embedder.encode(
                code_text, 
                convert_to_numpy=True
            ).tolist()
            purpose = item.get("GPT_purpose", "")
            
        if purpose.strip():
            item["purpose_embedding"] = code_embedder.encode(purpose).tolist()
        else:
            item["purpose_embedding"] = None
        
        # ❌ 删除所有旧字段（避免混淆）
        if 'code_embedding' in item:
            del item['code_embedding']
        if 'text_embedding' in item:
            del item['text_embedding']

    # 验证维度
    sample_dim = len(output_data[0]['retrieval_embedding'])
    print(f"✅ 向量生成完成: {sample_dim}D (期望: {expected_dim}D)")
    assert sample_dim == expected_dim, f"维度不匹配! {sample_dim} != {expected_dim}"
    # 1. 添加元数据字段
    print("\n🏷️ 添加元数据字段...")
    for item in output_data:
        item['meta'] = {
            'has_code': len(item.get('code_before_change', '')) > 50,
            'has_solution': len(item.get('solution', '')) > 20,
            'token_count': len(item.get('code_before_change', '').split())
        }
    print("✓ 元数据添加完成")

    # 2. 最终保存（包含向量）
    save_checkpoint(args.output_file_name, output_data)
    
    # 3. 质量检测
    quality_score = quality_check(output_data)

    # 4. 质量建议
    if quality_score < 0.6:
        print("\n⚠️ 建议操作:")
        print("  1. 检查 LLM 的 system prompt 是否足够严格")
        print("  2. 增加抽象质量验证的重试机制")
        print("  3. 手动检查几个低分样本")
    
    print(f"\n🎉 流程完成！知识库已保存至: output/knowledge/{args.output_file_name}")


def validate_output(output_data: List[Dict]):
    """
    验证输出是否包含下游需要的字段
    """
    print("\n📊 验证输出质量...")
    
    required_fields = [
        "GPT_purpose",
        "GPT_function", 
        "code_before_change",  # 关键!
        "vulnerability_behavior"
    ]
    
    missing_counts = {field: 0 for field in required_fields}
    
    for item in output_data:
        for field in required_fields:
            if not item.get(field) or str(item.get(field)).strip() == "":
                missing_counts[field] += 1
    
    print("字段完整性:")
    for field, count in missing_counts.items():
        status = "✅" if count == 0 else "⚠️"
        print(f"  {status} {field}: {len(output_data) - count}/{len(output_data)} 有效")
    
    # 检查代码长度
    code_lengths = [len(str(item.get("code_before_change", ""))) 
                   for item in output_data]
    if code_lengths:
        avg_len = sum(code_lengths) / len(code_lengths)
        print(f"\n平均代码长度: {avg_len:.0f} 字符")
        if avg_len < 50:
            print("⚠️ 警告: 代码字段可能未正确提取!")

def quality_check(output_data: List[Dict]):
    """知识库质量检测（5个维度）"""
    print("\n" + "="*50)
    print("📊 知识库质量报告")
    print("="*50)
    
    total = len(output_data)
    
    # 1️⃣ 抽象质量检测
    import re
    abstraction_scores = []
    for item in output_data:
        text = json.dumps(item.get('vulnerability_behavior', {}))
        # 检测具体标识符（camelCase/PascalCase）
        specifics = re.findall(r'\b[a-z]+[A-Z][a-zA-Z]*\b|\b[A-Z][a-z]+[A-Z][a-zA-Z]*\b', text)
        score = max(0, 1.0 - len(specifics) * 0.15)  # 每个具体标识符扣0.15分
        abstraction_scores.append(score)
    
    avg_abstraction = sum(abstraction_scores) / len(abstraction_scores)
    low_quality = sum(1 for s in abstraction_scores if s < 0.5)
    
    print(f"\n1. 抽象质量:")
    print(f"   平均分: {avg_abstraction:.2f}/1.0")
    print(f"   {'✅' if avg_abstraction > 0.7 else '⚠️'} 低质量样本: {low_quality}/{total} ({low_quality/total*100:.1f}%)")
    
    # 2️⃣ 字段完整性 - 修复版
    required = ['preconditions_for_vulnerability', 'trigger_condition', 
                'specific_code_behavior_causing_vulnerability']
    missing_any = 0
    for item in output_data:
        vb = item.get('vulnerability_behavior', {})
        # 👇 修复：直接检查字段是否存在且非空
        if not isinstance(vb, dict):
            missing_any += 1
            continue
        
        for field in required:
            value = vb.get(field, '')
            if not value or (isinstance(value, str) and not value.strip()):
                missing_any += 1
                break
        
        # 检查 solution 字段
        if not item.get('solution', '').strip():
            missing_any += 1

    print(f"\n2. 字段完整性:")
    print(f"   {'✅' if missing_any == 0 else '⚠️'} 缺失字段样本: {missing_any}/{total}")
    
    # 3️⃣ 代码长度分布
    code_lengths = [len(item.get('code_before_change', '')) for item in output_data]
    avg_len = sum(code_lengths) / len(code_lengths)
    too_short = sum(1 for l in code_lengths if l < 50)
    
    print(f"\n3. 代码质量:")
    print(f"   平均长度: {avg_len:.0f} 字符")
    print(f"   {'✅' if too_short < total*0.1 else '⚠️'} 过短代码(<50字符): {too_short}/{total}")
    
    # 4️⃣ 向量有效性
    invalid_emb = sum(1 for item in output_data 
                    if not item.get('retrieval_embedding') or
                        len(item.get('retrieval_embedding', [])) != 768)  # ✅ 检查CodeBERT维度
    
    print(f"\n4. 向量完整性:")
    print(f"   {'✅' if invalid_emb == 0 else '❌'} 无效向量: {invalid_emb}/{total}")
    
    # 5️⃣ 知识多样性（检查是否有大量重复）
    solution_set = set(item.get('solution', '')[:50] for item in output_data)
    diversity = len(solution_set) / total
    
    print(f"\n5. 知识多样性:")
    print(f"   {'✅' if diversity > 0.7 else '⚠️'} 唯一解决方案占比: {diversity:.1%}")
    
    # 🎯 总评分
    final_score = (
        avg_abstraction * 0.3 +  # 抽象质量权重最高
        (1 - missing_any/total) * 0.25 +
        (1 - too_short/total) * 0.2 +
        (1 - invalid_emb/total) * 0.15 +
        diversity * 0.1
    )
    
    print("\n" + "="*50)
    print(f"🎯 综合评分: {final_score:.2f}/1.0")
    if final_score >= 0.8:
        print("✅ 知识库质量优秀，可直接用于生产")
    elif final_score >= 0.6:
        print("⚠️ 知识库质量中等，建议优化抽象质量")
    else:
        print("❌ 知识库质量较差，需重新提取")
    print("="*50)
    
    return final_score

if __name__ == "__main__":
    args = parse_args()
    extract_knowledge_pipeline(args)
    