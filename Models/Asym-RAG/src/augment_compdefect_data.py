import pandas as pd
import json
import os
import sys
import numpy as np
from tqdm import tqdm
import torch

# 👇 修复：添加 VUL-RAG 目录到路径
current_file = os.path.abspath(__file__)
src_dir = os.path.dirname(current_file)  # VUL-RAG/src/
vul_rag_dir = os.path.dirname(src_dir)   # VUL-RAG/
sys.path.insert(0, vul_rag_dir)

# 现在可以导入了
from utils.llm_client import get_llm_client, generate_simple_prompt, extract_LLM_response_by_prefix
from utils.bm25_retriever import BM25Retriever
from sentence_transformers import SentenceTransformer

print("✓ All modules imported successfully")

# ========== 🆕 断点续传配置 ==========
CHECKPOINT_INTERVAL = 100  # 每处理100条保存一次
# ===================================

# --- [配置] ---
# ... (配置部分保持不变) ...
USE_MICRO = False  # 是否使用 micro 数据集  
TRAIN_KNOWLEDGE_BASE = 'output/knowledge/knowledge_base_train_comp_v3.json'

if USE_MICRO:
    COMPDEFECT_INPUT_JSON = 'Data/train/compdefect_train_small_dataset.json'
    KNOWLEDGE_JSON_PATH = TRAIN_KNOWLEDGE_BASE  # ✅ 用训练集知识库
    OUTPUT_CSV = 'results/train_micro_with_rag.csv'
else:
    COMPDEFECT_INPUT_JSON = 'Data/test/compdefect_test_full_dataset.json'
    KNOWLEDGE_JSON_PATH = TRAIN_KNOWLEDGE_BASE  
    OUTPUT_CSV = 'Data/test_with_rag_v3.0.csv'

PURPOSE_CACHE_FILE = 'results/purpose_cache_test.csv'  # 用于缓存提取的 purpose
# 实际构建记得上下游程序都用codebert-base,而非minilm
# 在第34-40行的配置块后添加：
if USE_MICRO:
    CHECKPOINT_FILE = 'results/checkpoint_progress_micro.json'
else:
    CHECKPOINT_FILE = 'results/checkpoint_progress_full.json'
TOP_K = 1  # 最终返回的知识数量（保持1条，确保质量）  
RETRIEVAL_TOP_N = 15  # 最终检索返回的知识数量

BM25_SCORE_RATIO = 0.25  # BM25 分数权重
CODEBERT_SCORE_RATIO = 0.35  # CodeBERT 语义相
CODEBERT_PURPOSE_WEIGHT = 0.4  # CodeBERT purpose 相似度权重（在总分中的占比）

LLM_MODEL_NAME = "qwen-flash"  # 用于 purpose 提取的 LLM 模型名称

RETRIEVE_WEIGHT = {
    "purpose": 1.0,
    "function": 1.0,
    "code": 1.0
}
# ==========================================

# ============ 全局变量 ============
GLOBAL_PURPOSE_RETRIEVER = None
GLOBAL_FUNCTION_RETRIEVER = None
GLOBAL_CODE_RETRIEVER = None
GLOBAL_LLM_CLIENT = None
KNOWLEDGE_BASE = []
GLOBAL_CODEBERT_MODEL = None
KNOWLEDGE_CODE_EMBEDDINGS = []
KNOWLEDGE_PURPOSE_EMBEDDINGS = []  # 🆕 预计算的 purpose 向量# 预计算的知识库代码向量
BUGTYPE_TO_INDICES = {} 
# =================================


# 👇 新增：CodeBERT 导入
try:
    from sentence_transformers import SentenceTransformer
    print("✓ Successfully imported SentenceTransformer for CodeBERT")
except ImportError:
    print("✗ Error: Could not import SentenceTransformer. Run: pip install sentence-transformers")

# ========== 🆕 断点续传函数 ==========
def load_checkpoint():
    """加载上次的进度"""
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, 'r') as f:
                checkpoint = json.load(f)
            print(f"📂 Found checkpoint: Resume from index {checkpoint['last_index']}")
            return checkpoint
        except Exception as e:
            print(f"⚠ Checkpoint file corrupted: {e}")
    return {'last_index': -1, 'results': []}

def save_checkpoint(last_index, results):
    """保存当前进度"""
    os.makedirs(os.path.dirname(CHECKPOINT_FILE), exist_ok=True)
    with open(CHECKPOINT_FILE, 'w') as f:
        json.dump({
            'last_index': last_index,
            'results': results
        }, f)
    print(f"💾 Checkpoint saved at index {last_index}")

def clear_checkpoint():
    """完成后删除断点文件"""
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        print("🗑️ Checkpoint cleared")
# ===================================

# [LLM 初始化]
def initialize_llm_client():
    """初始化LLM客户端（用于purpose提取）"""
    global GLOBAL_LLM_CLIENT
    try:
        # [修改点 1]: 调用直接导入的 get_llm_client
        GLOBAL_LLM_CLIENT = get_llm_client(LLM_MODEL_NAME) # 假设 gpt-3.5-turbo 映射到 OpenaiClient
        print("✓ LLM client initialized for purpose extraction")
        return True
    except Exception as e:
        print(f"✗ Failed to initialize LLM client: {e}")
        return False

# [Purpose 提取]
def extract_purpose_with_llm(bug_code):
    """
    使用LLM提取代码的功能目的
    """
    if GLOBAL_LLM_CLIENT is None:
        return ""

    prompt = f"""This is a Java code snippet.

Code:
'''
{bug_code}
'''

What is the purpose of the function in the above code snippet? \
Please summarize the answer in one sentence with following format: Function purpose: \"\"
"""
    try:
        # [修改点 2]: 调用直接导入的 generate_simple_prompt
        messages = generate_simple_prompt(prompt)
        response = GLOBAL_LLM_CLIENT.generate_text(
            messages, 
            {"temperature": 0.2, "max_tokens": 100}
        )
        # [修改点 3]: 调用直接导入的 extract_LLM_response_by_prefix
        purpose = extract_LLM_response_by_prefix(
            response, 
            "Function purpose:"
        )
        return purpose.strip()
    except Exception as e:
        print(f"Warning: Purpose extraction failed: {e}")
        return "" 

# ... (initialize_retrievers, retrieve_knowledge_3way, augment_data 保持不变) ...

def initialize_retrievers():
    global KNOWLEDGE_BASE, GLOBAL_PURPOSE_RETRIEVER, GLOBAL_FUNCTION_RETRIEVER, GLOBAL_CODE_RETRIEVER
    global GLOBAL_CODEBERT_MODEL, KNOWLEDGE_CODE_EMBEDDINGS
    global KNOWLEDGE_PURPOSE_EMBEDDINGS
    
    print(f"Loading knowledge base from {KNOWLEDGE_JSON_PATH}...")
    try:
        with open(KNOWLEDGE_JSON_PATH, 'r', encoding='utf-8') as f:
            KNOWLEDGE_BASE = json.load(f)
        print(f"✓ Loaded {len(KNOWLEDGE_BASE)} knowledge items")
    except Exception as e:
        print(f"✗ Error loading knowledge base: {e}")
        return False

    print(f"Building BM25 indices (3-way retrieval) using SpaCy tokenizer...")
    
    purpose_list = []
    function_list = []
    code_list = []
    
    for item in KNOWLEDGE_BASE:
        purpose_list.append(str(item.get("GPT_purpose", "")))    # 抽象目的
        function_list.append(str(item.get("GPT_function", "")))   # 详细行为
        code_list.append(str(item.get("code_before_change", ""))) # 代码
    
    GLOBAL_PURPOSE_RETRIEVER = BM25Retriever()
    GLOBAL_PURPOSE_RETRIEVER.set_corpus(purpose_list)
    
    GLOBAL_FUNCTION_RETRIEVER = BM25Retriever()
    GLOBAL_FUNCTION_RETRIEVER.set_corpus(function_list)
    
    GLOBAL_CODE_RETRIEVER = BM25Retriever()
    GLOBAL_CODE_RETRIEVER.set_corpus(code_list)
    
    print("✓ 3-way BM25 retrievers initialized")
    
    # 👇 新增：初始化 CodeBERT 并预计算知识库向量
    try:

        print("Initializing CodeBERT model...")
        GLOBAL_CODEBERT_MODEL = SentenceTransformer(
            'microsoft/codebert-base',
            device='cuda' if torch.cuda.is_available() else 'cpu'  # 自动使用GPU
        )
        GLOBAL_CODEBERT_MODEL.max_seq_length = 512  # ✅ 设置最大序列长度
        print(f"✓ CodeBERT loaded on {GLOBAL_CODEBERT_MODEL.device}")
    
        # ✅ 在模型初始化后获取维度
        model_dim = GLOBAL_CODEBERT_MODEL.get_sentence_embedding_dimension()
        print(f"   Model embedding dimension: {model_dim}")    
        
        # ✅ 新代码：直接加载预存向量
        print("Loading pre-computed embeddings from knowledge base...")
        KNOWLEDGE_CODE_EMBEDDINGS = []

        model_dim = GLOBAL_CODEBERT_MODEL.get_sentence_embedding_dimension()

        for item in tqdm(KNOWLEDGE_BASE, desc="Loading embeddings"):
            if "retrieval_embedding" in item and item["retrieval_embedding"]:
                KNOWLEDGE_CODE_EMBEDDINGS.append(np.array(item["retrieval_embedding"]))
            else:
                # ✅ 添加零向量
                print(f"⚠ Warning: Missing retrieval_embedding, using zero vector")
                KNOWLEDGE_CODE_EMBEDDINGS.append(np.zeros(model_dim))  

        KNOWLEDGE_CODE_EMBEDDINGS = np.array(KNOWLEDGE_CODE_EMBEDDINGS)
        print(f"✓ Loaded embeddings, shape: {KNOWLEDGE_CODE_EMBEDDINGS.shape}")
        
        # 🆕 ===== 加载 Purpose Embeddings =====
        print("Loading pre-computed purpose embeddings...")
        KNOWLEDGE_PURPOSE_EMBEDDINGS = []

        for item in tqdm(KNOWLEDGE_BASE, desc="Loading purpose embeddings"):
            if "purpose_embedding" in item and item["purpose_embedding"]:
                KNOWLEDGE_PURPOSE_EMBEDDINGS.append(np.array(item["purpose_embedding"]))
            else:
                # 如果没有 purpose embedding，使用零向量
                KNOWLEDGE_PURPOSE_EMBEDDINGS.append(np.zeros(model_dim))

        KNOWLEDGE_PURPOSE_EMBEDDINGS = np.array(KNOWLEDGE_PURPOSE_EMBEDDINGS)
        print(f"✓ Loaded purpose embeddings, shape: {KNOWLEDGE_PURPOSE_EMBEDDINGS.shape}")
 
        
           # 👇 ===== 在这里添加 bugType 索引构建 ===== 
        print("\n🔨 Building bugType index for 2-level retrieval...")
        from collections import defaultdict
        
        global BUGTYPE_TO_INDICES
        BUGTYPE_TO_INDICES = defaultdict(list)

        for idx, item in enumerate(KNOWLEDGE_BASE):
            bug_type = item.get("bugType", "UNKNOWN")
            BUGTYPE_TO_INDICES[bug_type].append(idx)

        print(f"✅ BugType index built: {len(BUGTYPE_TO_INDICES)} types")
        for bug_type, indices in sorted(BUGTYPE_TO_INDICES.items(), 
                                    key=lambda x: len(x[1]), 
                                    reverse=True)[:5]:
            print(f"   {bug_type}: {len(indices)} items")
            # ===== 索引构建结束 ===== 👆
    
    
    except Exception as e:
        print(f"⚠ CodeBERT initialization failed: {e}")
        print("  Falling back to BM25-only mode")
        GLOBAL_CODEBERT_MODEL = None
        KNOWLEDGE_CODE_EMBEDDINGS = []
        KNOWLEDGE_PURPOSE_EMBEDDINGS = [] 
    
    return True

# ✅ 改为智能截断（保留完整句子）
def smart_truncate(text, max_len):
    """截断到最后一个完整单词"""
    if len(text) <= max_len:
        return text
    # 找到最后一个空格
    truncated = text[:max_len].rsplit(' ', 1)[0]
    return truncated + "..."

def retrieve_knowledge_3way(args):
    """混合检索：BM25 + CodeBERT（改进版）"""
    bug_code, bug_type, extracted_purpose, query_id = args
    global GLOBAL_CODEBERT_MODEL, BUGTYPE_TO_INDICES
        
    # ===== Step 0.2: bugType 预过滤 =====
    valid_indices = None
    if bug_type and bug_type in BUGTYPE_TO_INDICES:
        valid_indices = set(BUGTYPE_TO_INDICES[bug_type])
    
    # ===== Step 1: 获取 purpose 检索用文本 =====
    search_text = extracted_purpose if extracted_purpose else bug_code

    # ===== Step 2: BM25 Candidates =====
    purpose_indices = GLOBAL_PURPOSE_RETRIEVER.search(search_text, top_n=RETRIEVAL_TOP_N)
    function_indices = GLOBAL_FUNCTION_RETRIEVER.search(bug_code, top_n=RETRIEVAL_TOP_N)
    code_indices = GLOBAL_CODE_RETRIEVER.search(bug_code, top_n=RETRIEVAL_TOP_N)

    candidate_indices = set(purpose_indices + function_indices + code_indices)
    
    # 🔧 改进：应用bugType过滤（如果有的话）
    if valid_indices is not None:
        same_type_candidates = candidate_indices & valid_indices
        
        if len(same_type_candidates) >= TOP_K:
            # 有足够的同类型候选，使用同类型
            candidate_indices = same_type_candidates
        elif len(same_type_candidates) > 0:
            # 有一些同类型，但不够，补充其他类型
            candidate_indices = candidate_indices  # 使用全部候选
            # print(f"   ℹ️ Only {len(same_type_candidates)} same-type, using all")
        else:
            # 完全没有同类型，使用全部候选（不输出警告）
            pass
    
    # 🔧 改进：确保至少有候选
    if not candidate_indices:
        candidate_indices = set(purpose_indices[:5] + function_indices[:5])
        if not candidate_indices:
            candidate_indices = set(range(min(5, len(KNOWLEDGE_BASE))))

    # =========================
    # Step 3: 计算 BM25 分数
    # =========================
    def rank_score(rank, weight):
        return (1.0 / (rank + 1)) * weight

    bm25_scores = {}
    for idx in candidate_indices:
        r_p = purpose_indices.index(idx) if idx in purpose_indices else RETRIEVAL_TOP_N * 2
        r_f = function_indices.index(idx) if idx in function_indices else RETRIEVAL_TOP_N * 2
        r_c = code_indices.index(idx) if idx in code_indices else RETRIEVAL_TOP_N * 2

        score = (
            rank_score(r_p, RETRIEVE_WEIGHT["purpose"]) +
            rank_score(r_f, RETRIEVE_WEIGHT["function"]) +
            rank_score(r_c, RETRIEVE_WEIGHT["code"])
        )
        bm25_scores[idx] = score

    # normalize BM25
    max_bm25 = max(bm25_scores.values()) if bm25_scores else 1.0
    bm25_scores = {k: v / max_bm25 for k, v in bm25_scores.items()}

    # =========================
    # Step 4: CodeBERT 语义相似度
    # =========================
    semantic_scores = {}
    semantic_purpose_scores = {}


    if GLOBAL_CODEBERT_MODEL is not None and len(KNOWLEDGE_CODE_EMBEDDINGS) > 0:

        try:
            query_emb = GLOBAL_CODEBERT_MODEL.encode(bug_code, convert_to_numpy=True)

            # 🆕 新增：purpose 向量计算
            query_purpose_emb = None
            if extracted_purpose.strip():
                query_purpose_emb = GLOBAL_CODEBERT_MODEL.encode(
                    extracted_purpose, 
                    convert_to_numpy=True
                )

            for idx in candidate_indices:
                if idx < len(KNOWLEDGE_CODE_EMBEDDINGS):
                    kb_emb = KNOWLEDGE_CODE_EMBEDDINGS[idx]
                    similarity = np.dot(query_emb, kb_emb) / (
                        np.linalg.norm(query_emb) * np.linalg.norm(kb_emb) + 1e-8
                    )
                    semantic_scores[idx] = float(similarity)
                else:
                    semantic_scores[idx] = 0.0
                # 🆕 Purpose 相似度（新增）
                if query_purpose_emb is not None and idx < len(KNOWLEDGE_PURPOSE_EMBEDDINGS):
                    kb_purpose_emb = KNOWLEDGE_PURPOSE_EMBEDDINGS[idx]
                    
                    # 检查是否为零向量
                    if np.linalg.norm(kb_purpose_emb) > 1e-8:
                        purpose_sim = np.dot(query_purpose_emb, kb_purpose_emb) / (
                            np.linalg.norm(query_purpose_emb) * np.linalg.norm(kb_purpose_emb) + 1e-8
                        )
                        semantic_purpose_scores[idx] = float(purpose_sim)
                    else:
                        semantic_purpose_scores[idx] = 0.0
                else:
                    semantic_purpose_scores[idx] = 0.0
                    
        except Exception as e:
            print(f"⚠ Semantic scoring failed: {e}")
            semantic_scores = {idx: 0.0 for idx in candidate_indices}
            semantic_purpose_scores = {idx: 0.0 for idx in candidate_indices}
    else:
        semantic_scores = {idx: 0.0 for idx in candidate_indices}
        semantic_purpose_scores = {idx: 0.0 for idx in candidate_indices}

    # =========================
    # Step 5: 混合打分
    # =========================
    final_scores = {
        idx: BM25_SCORE_RATIO * bm25_scores.get(idx, 0.0) +
             CODEBERT_SCORE_RATIO * semantic_scores.get(idx, 0.0) +
             CODEBERT_PURPOSE_WEIGHT * semantic_purpose_scores.get(idx, 0.0)
        for idx in candidate_indices
    }

    # =========================
    # Step 6: Top-K 排序
    # =========================
    sorted_items = sorted(final_scores.items(), key=lambda x: x[1], reverse=True)
    #final_indices = [idx for idx, _ in sorted_items[:TOP_K]]
    
    final_indices = []
    for idx, score in sorted_items:
        kb_item = KNOWLEDGE_BASE[idx]
        
        # 🆕 [新增] 排除自身逻辑
        # 只有当 query_id 不为空，且与知识库条目的 ID 相同时才跳过
        if query_id and str(kb_item.get('id', 'KB_NO_ID')) == str(query_id):
            print(f"   ⚠ Skipping self-match at index {idx} (ID: {kb_item.get('id', 'N/A')})")
            continue 
            
        final_indices.append(idx)
        if len(final_indices) >= TOP_K:
            break

    # =========================
    # Step 7: 拼装输出（保持完全一致）
    # =========================
    retrieved_texts = []

    for idx, final_idx in enumerate(final_indices):
        item = KNOWLEDGE_BASE[final_idx]

        if "vulnerability_behavior" in item:
            # 🎯 提取三个关键信息
            # 1. bugType（分类任务的显式标签）
            bug_type_hint = item.get('bugType', 'UNKNOWN')
            
            # 2. solution（修复意图的简短描述）
            solution = item.get('solution', '')
            short_sol = smart_truncate(solution, 60)  
            
            # 3. fix_code_template（修复的代码模板）
            fix_template = item.get('fix_code_template', '').strip()
            
            # 🔧 平衡版拼装
            if fix_template and fix_template != 'N/A' :
                # 有有效模板：类型 + 方案 + 模板（两行）
                formatted = (
                    f"// Type: {bug_type_hint} | "
                    f"Intention: {short_sol} | "
                    f"Template: {fix_template}"
                )
            else:
                formatted = f"// Type: {bug_type_hint} | Intention: {short_sol}"
        
        else:
            # Fallback（旧数据兼容）
            bug_type_hint = item.get('bugType', 'UNKNOWN')
            purpose = smart_truncate(item.get('GPT_purpose', ''), 60)
            formatted = f"// Type: {bug_type_hint} | Purpose: {purpose}"

        retrieved_texts.append(formatted)

    # 🎯 用单换行符连接（节省 token）
    return "\n".join(retrieved_texts)

def augment_data():
    if not initialize_retrievers():
        print("✗ Failed to initialize retrievers")
        return

    initialize_llm_client()
    
    print(f"\nLoading CompDefect data from {COMPDEFECT_INPUT_JSON}...")
    try:
        with open(COMPDEFECT_INPUT_JSON, 'r', encoding='utf-8') as f:
            data_list = json.load(f)
        df = pd.DataFrame(data_list)
        print(f"✓ Loaded {len(df)} items")
    except Exception as e:
        print(f"✗ Error loading JSON: {e}")
        return
    
    # 检查 bugType 字段
    if 'bugType' not in df.columns:
        print("⚠️ Warning: 'bugType' column not found in data!")
        print(f"   Available columns: {df.columns.tolist()}")
        print("   Proceeding without bugType filtering...")
    
    # ========== Purpose Cache 生成 ==========
    if os.path.exists(PURPOSE_CACHE_FILE):
        print(f"\n📂 Found cached purposes, loading from {PURPOSE_CACHE_FILE}...")
        try:
            purpose_df = pd.read_csv(PURPOSE_CACHE_FILE)
            
            df = df.merge(
                purpose_df[['BugCode', 'extracted_purpose']], 
                on='BugCode', 
                how='left'
            )
            
            unmatched = df['extracted_purpose'].isna().sum()
            if unmatched > 0:
                print(f"⚠️ Warning: {unmatched}/{len(df)} items have no matched purpose")
                print(f"   Will re-extract missing purposes...")
                
                #missing_mask = df['extracted_purpose'].isna()
                #if 'bugType' in df.columns:
                    #missing_mask = missing_mask & (df['bugType'] != 'CLEAN')
                missing_mask = df['extracted_purpose'].isna()
                
                missing_indices = df[missing_mask].index.tolist()
                missing_codes = df.loc[missing_mask, 'BugCode'].fillna("").tolist()
                
                print(f"\n🔍 Extracting {len(missing_codes)} missing purposes (excluding CLEAN)...")
                from concurrent.futures import ThreadPoolExecutor
                from time import sleep

                def extract_with_retry(code, max_retries=3):
                    """带重试的purpose提取"""
                    if not code.strip():
                        return ""
                    
                    for attempt in range(max_retries):
                        try:
                            return extract_purpose_with_llm(code)
                        except Exception as e:
                            if attempt < max_retries - 1:
                                sleep(1)  # 等待1秒后重试
                            else:
                                print(f"  ❌ Failed after {max_retries} attempts: {str(e)[:50]}")
                                return ""

                with ThreadPoolExecutor(max_workers=2) as executor:  # 降低并发数避免API限流
                    missing_purposes = list(tqdm(
                        executor.map(extract_with_retry, missing_codes),
                        total=len(missing_codes),
                        desc="Extracting missing"
                    ))
                
                df.loc[missing_indices, 'extracted_purpose'] = missing_purposes
                
                updated_cache = df[['BugCode', 'extracted_purpose']].copy()
                updated_cache.to_csv(PURPOSE_CACHE_FILE, index=False)
                print(f"✓ Updated cache saved to {PURPOSE_CACHE_FILE}")
            else:
                print(f"✓ All {len(df)} items matched successfully")
            
            df['extracted_purpose'] = df['extracted_purpose'].fillna("")
            
        except Exception as e:
            print(f"⚠️ Error loading cache: {e}")
            print("   Will regenerate all purposes...")
            if os.path.exists(PURPOSE_CACHE_FILE):
                os.remove(PURPOSE_CACHE_FILE)
            df['extracted_purpose'] = None

    if not os.path.exists(PURPOSE_CACHE_FILE) or 'extracted_purpose' not in df.columns or df['extracted_purpose'].isna().all():
        print(f"\n🔍 No valid cache found. Extracting all purposes with LLM (excluding CLEAN)...")
        
        non_clean_mask = pd.Series([True] * len(df), index=df.index)
        clean_mask = pd.Series([False] * len(df), index=df.index) # 实际上没有被跳过的了

        non_clean_codes = df.loc[non_clean_mask, 'BugCode'].fillna("").tolist()
        non_clean_indices = df[non_clean_mask].index.tolist()

        print(f"   Extracting purposes for ALL {len(non_clean_codes)} samples (including CLEAN)...")

        
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as executor:
            non_clean_purposes = list(tqdm(
                executor.map(
                    lambda code: extract_purpose_with_llm(code) if code.strip() else "", 
                    non_clean_codes
                ),
                total=len(non_clean_codes),
                desc="Extracting purposes"
            ))
        
        df['extracted_purpose'] = ""
        df.loc[non_clean_indices, 'extracted_purpose'] = non_clean_purposes
        
        df.loc[clean_mask, 'extracted_purpose'] = "" 
        
        os.makedirs(os.path.dirname(PURPOSE_CACHE_FILE), exist_ok=True)
        df[['BugCode', 'extracted_purpose']].to_csv(PURPOSE_CACHE_FILE, index=False)
        print(f"✓ All purposes saved to {PURPOSE_CACHE_FILE}")
        print(f"   (CLEAN samples: {clean_mask.sum()}, extracted: {len(non_clean_purposes)})")
    
    # ========== 🔧 修复：断点续传逻辑 ==========
    checkpoint = load_checkpoint()
    start_index = checkpoint['last_index'] + 1
    
    # 🆕 初始化结果列表（确保长度正确）
    if start_index == 0:
        # 全新开始
        retrieved_knowledge_list = []
    else:
        # 续传：从 checkpoint 恢复
        retrieved_knowledge_list = checkpoint['results']
        print(f"🔄 Resuming from index {start_index}/{len(df)}")
        print(f"   Already processed: {len(retrieved_knowledge_list)} items")
        
        # 🔧 验证 checkpoint 数据完整性
        if len(retrieved_knowledge_list) != start_index:
            print(f"⚠️ Warning: Checkpoint mismatch!")
            print(f"   Expected {start_index} items, got {len(retrieved_knowledge_list)}")
            print(f"   Adjusting start_index to {len(retrieved_knowledge_list)}")
            start_index = len(retrieved_knowledge_list)
    
    print(f"\nRetrieving knowledge with 3-way search (Parallel Processing)...")
    
    # 准备任务（只处理未完成的部分）
    from concurrent.futures import ThreadPoolExecutor, as_completed
    
    tasks = []
    task_to_df_index = {}  # 🆕 映射：任务索引 -> DataFrame索引
    
    for df_idx in range(start_index, len(df)):
        row = df.iloc[df_idx]
        bug_code = row.get('BugCode', "")
        bug_type = row.get('bugType', None)
        purpose = row.get('extracted_purpose', "")  
        query_id = row.get('id', None)
    
        
        # 🔥 修复：如果是测试集，强制关闭 bug_type 预过滤（防止泄露）
        # 依赖纯语义和 BM25 去检索最相似的知识
        if not USE_MICRO and "test" in COMPDEFECT_INPUT_JSON.lower():
            search_type = None 
        elif bug_type == "CLEAN":
            search_type = None
        else:
            search_type = bug_type
        

        if pd.isna(bug_code) or str(bug_code).strip() == "" :
            tasks.append(None)
            task_to_df_index[len(tasks) - 1] = df_idx
        else:
            current_id = str(row.get('id', '')) # 假设 CSV/JSON 里有 'id' 字段
            tasks.append((str(bug_code), search_type, purpose, current_id))
            task_to_df_index[len(tasks) - 1] = df_idx
    
    max_workers = 6
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有非空任务
        future_to_task_idx = {}
        for task_idx, task in enumerate(tasks):
            if task is not None:
                future = executor.submit(retrieve_knowledge_3way, task)
                future_to_task_idx[future] = task_idx
        
        # 收集结果
        results_dict = {}  # 🔧 key: 任务索引（相对于tasks）
        
        try:
            for future in tqdm(as_completed(future_to_task_idx), total=len(future_to_task_idx), desc="Processing"):
                task_idx = future_to_task_idx[future]
                try:
                    result = future.result()
                    results_dict[task_idx] = result
                except Exception as e:
                    df_idx = task_to_df_index[task_idx]
                    print(f"\n⚠️ Error at DataFrame index {df_idx} (task {task_idx}): {e}")
                    results_dict[task_idx] = ""
                
                # 🔧 定期保存断点（修复版）
                if len(results_dict) % CHECKPOINT_INTERVAL == 0:
                    # 构建完整的结果列表
                    temp_results = retrieved_knowledge_list.copy()
                    for i in range(len(tasks)):
                        if tasks[i] is None:
                            temp_results.append("")
                        else:
                            temp_results.append(results_dict.get(i, ""))
                    
                    # 当前处理到的最后一个索引
                    current_last_index = start_index + len(results_dict) - 1
                    save_checkpoint(current_last_index, temp_results[:current_last_index + 1])
        
        except KeyboardInterrupt:
            print("\n⚠️ Program interrupted! Saving checkpoint...")
            # 保存已完成的部分
            temp_results = retrieved_knowledge_list.copy()
            for i in range(len(tasks)):
                if i in results_dict:
                    if tasks[i] is None:
                        temp_results.append("")
                    else:
                        temp_results.append(results_dict[i])
                else:
                    break  # 未完成的任务停止
            
            current_last_index = len(temp_results) - 1
            save_checkpoint(current_last_index, temp_results)
            print("💡 Run the script again to resume from where you left off")
            return
            
        except Exception as e:
            print(f"\n❌ Unexpected error: {e}")
            # 同样保存已完成的部分
            temp_results = retrieved_knowledge_list.copy()
            for i in range(len(tasks)):
                if i in results_dict:
                    if tasks[i] is None:
                        temp_results.append("")
                    else:
                        temp_results.append(results_dict[i])
                else:
                    break
            
            current_last_index = len(temp_results) - 1
            save_checkpoint(current_last_index, temp_results)
            raise
    
    # 🔧 整理最终结果（按任务顺序）
    for i, task in enumerate(tasks):
        if task is None:
            retrieved_knowledge_list.append("")
        else:
            retrieved_knowledge_list.append(results_dict.get(i, ""))
    
    # 验证长度
    print(f"\n🔍 Final check:")
    print(f"   DataFrame rows: {len(df)}")
    print(f"   Retrieved results: {len(retrieved_knowledge_list)}")

    # 🔧 修复长度不匹配（更安全的版本）
    if len(retrieved_knowledge_list) < len(df):
        print(f"⚠️ Length mismatch! Processing remaining {len(df) - len(retrieved_knowledge_list)} items...")
        
        for df_idx in range(len(retrieved_knowledge_list), len(df)):
            row = df.iloc[df_idx]
            bug_code = row.get('BugCode', "")
            bug_type = row.get('bugType', None)
            purpose = row.get('extracted_purpose', "")
            query_id = row.get('id', None)           
            
            if pd.isna(bug_code) or str(bug_code).strip() == "":
                retrieved_knowledge_list.append("")
            else:
                try:
                    search_type = None if bug_type == "CLEAN" else bug_type        
                    # 调用检索
                                       # 2. 调用检索：
                    # 注意：必须传入 4 个参数，包括 query_id 用于防止训练集自检索泄露
                    args_tuple = (str(bug_code), search_type, purpose, query_id)
                    result = retrieve_knowledge_3way(args_tuple)
                    # 如果检索结果为空（确实没找到相似的），那就空着，这没问题
                    retrieved_knowledge_list.append(result)
                   
                except Exception as e:
                    print(f"⚠️ Error at index {df_idx}: {e}")
                    retrieved_knowledge_list.append("")
        
        print(f"✅ Length fixed: {len(retrieved_knowledge_list)} == {len(df)}")
    
    elif len(retrieved_knowledge_list) > len(df):
        print(f"⚠️ Warning: Too many results! Truncating to {len(df)}")
        retrieved_knowledge_list = retrieved_knowledge_list[:len(df)]

    # 赋值到 DataFrame
    df['retrieved_knowledge'] = retrieved_knowledge_list
    
    # 构建最终输出
    compdefect_cols = ['bugType', 'BugCode', 'FixCode', 'CleanCode']
    optional_cols = ['projectName', 'fixCommit', 'buggyCommit']
    final_cols = compdefect_cols.copy()
    for col in optional_cols:
        if col in df.columns:
            final_cols.append(col)
    final_cols.append('retrieved_knowledge')
    df_final = df[final_cols]
    
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df_final.to_csv(OUTPUT_CSV, index=False)

    # 完成后清理断点
    clear_checkpoint()

    print(f"\n✓ Done! Saved to: {OUTPUT_CSV}")
    
    # 🆕 输出统计信息
    print(f"\n📊 Statistics:")
    non_empty = df_final['retrieved_knowledge'].apply(lambda x: len(str(x).strip()) > 0).sum()
    print(f"   Total samples: {len(df_final)}")
    print(f"   With knowledge: {non_empty}")
    print(f"   Empty (CLEAN/error): {len(df_final) - non_empty}")

if __name__ == '__main__':
    augment_data()