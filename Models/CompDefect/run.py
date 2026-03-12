import argparse
import os
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
import pickle
import random
import concurrent.futures
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, SequentialSampler, RandomSampler
from tqdm import tqdm
from transformers import RobertaConfig, RobertaModel, RobertaTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW 
from tree_sitter import Language, Parser
import json
from Models.CompDefect.model import CompDefect as Model
from parser import DFG_java
from parser import remove_comments_and_docstrings, tree_to_token_index, index_to_code_token
from utils.myLogger import logging
import re


MODEL_CLASSES = {'roberta': (RobertaConfig, RobertaModel, RobertaTokenizer)}
# 知识全局上限：10% source_length（例如 448 -> 44）
MAX_KNOWLEDGE_RATIO = 0.1


# load parser
dfg_function = {'java': DFG_java}
parsers = {}
for lang in dfg_function:
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    LIBRARY_PATH = os.path.join(PROJECT_ROOT, 'parser', 'my-languages.so')
    if not os.path.exists(LIBRARY_PATH):
    # 尝试在 Windows 上常见的 .dll 扩展名
        LIBRARY_PATH = os.path.join(PROJECT_ROOT, 'parser', 'my-languages.dll')

    Language = Language(LIBRARY_PATH, lang)
    parser = Parser()
    parser.set_language(Language)
    parser = [parser, dfg_function[lang]]
    parsers[lang] = parser


# remove comments, tokenize and extract dataflow
def extract_dataflow(code, parser, lang):
    code = remove_comments_and_docstrings(code, lang)

    try:
        tree = parser[0].parse(bytes(code, 'utf8'))
        root_node = tree.root_node

        # get token's (start_point, end_point)
        tokens_index = tree_to_token_index(root_node)

        # get token's source_code
        code = code.split('\n')
        code_tokens = [index_to_code_token(idx, code) for idx in tokens_index]

        index_to_code = {}
        for idx, (index, code) in enumerate(zip(tokens_index, code_tokens)):
            index_to_code[index] = (idx, code)

        try:
            DFG, _ = parser[1](root_node, index_to_code, {})
        except:
            DFG = []
            logging.warning(f'dfg is empty')

        DFG = sorted(DFG, key=lambda x: x[1])
        indexs = set()
        for d in DFG:
            if len(d[-1]) != 0:
                indexs.add(d[1])
            for x in d[-1]:
                indexs.add(x)
        new_DFG = []
        for d in DFG:
            if d[1] in indexs:
                new_DFG.append(d)

        dfg = new_DFG
    except:
        dfg = []
        logging.warning(f'dfg is empty')
    return code_tokens, dfg


class Example(object):
    """a single data instance"""

    def __init__(self, bug_type, fix_func, bug_func, clean_func, index, retrieved_knowledge):
            self.fix_func = fix_func
            self.bug_func = bug_func
            self.clean_func = clean_func
            self.bug_type = bug_type
            self.index = index
            self.retrieved_knowledge = retrieved_knowledge 


def read_examples(filename, sample_frac=None, random_state=42, drop_problem_row=True):
    examples = []
    data = pd.read_csv(filename, lineterminator='\n')
    data.columns = data.columns.str.strip()

    logging.info(f"📋 Loading {filename}, columns: {data.columns.tolist()}")

    # 移除卡死的数据行（仅训练集）
    if drop_problem_row and ('train' in filename) and (len(data) > 4758):
        logging.warning("Dropping problematic row 4758...")
        data = data.drop(data.index[4758]).reset_index(drop=True)

    # ✅ 可选抽样：默认 None 表示全量
    if sample_frac is not None and sample_frac < 1.0:
        if 'train' in filename:
            logging.info(f"Original train size: {len(data)}")
            data = data.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
            logging.info(f"Sampled train size: {len(data)}")
        elif ('val' in filename) or ('dev' in filename) or ('valid' in filename):
            logging.info(f"Original val size: {len(data)}")
            data = data.sample(frac=sample_frac, random_state=random_state).reset_index(drop=True)
            logging.info(f"Sampled val size: {len(data)}")

    data = data.reset_index(drop=True)
    if 'index' not in data.columns:
        data['index'] = range(len(data))

    # 列重命名（存在才改，避免 KeyError）
    rename_map = {'FixCode': 'func_code_fix', 'BugCode': 'func_code_bug', 'CleanCode': 'func_code_clean'}
    data = data.rename(columns={k: v for k, v in rename_map.items() if k in data.columns})

    if 'retrieved_knowledge' not in data.columns:
        logging.warning(f"⚠️  '{filename}' missing 'retrieved_knowledge' column, filling with empty string")
        data['retrieved_knowledge'] = ''
    else:
        logging.info(f"✅ '{filename}' has 'retrieved_knowledge' column")

    required = ['bugType', 'func_code_fix', 'func_code_bug', 'func_code_clean', 'index', 'retrieved_knowledge']
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Missing columns in {filename}: {missing}. Available: {data.columns.tolist()}")

    data = data[required]

    for item in data.values.tolist():
        examples.append(Example(*item))

    return examples


class InputFeatures(object):
    def __init__(self,
                 example_id,
                 bug_ids, bug_mask, bug_position_ids, bug_dfg_to_code, bug_dfg_to_dfg,
                 clean_ids, clean_mask, clean_position_ids, clean_dfg_to_code, clean_dfg_to_dfg,
                 fix_ids, fix_mask,
                 label,
                 knowledge_ids, knowledge_mask  
                 ):
        self.example_id = example_id
        # bug_func
        self.bug_ids = bug_ids
        self.bug_mask = bug_mask
        self.bug_position_ids = bug_position_ids
        self.bug_dfg_to_code = bug_dfg_to_code
        self.bug_dfg_to_dfg = bug_dfg_to_dfg
        self.label = label

        # clean_func
        self.clean_ids = clean_ids
        self.clean_mask = clean_mask
        self.clean_position_ids = clean_position_ids
        self.clean_dfg_to_code = clean_dfg_to_code
        self.clean_dfg_to_dfg = clean_dfg_to_dfg

        # fix_func
        self.fix_ids = fix_ids
        self.fix_mask = fix_mask
        
        self.knowledge_ids = knowledge_ids
        self.knowledge_mask = knowledge_mask

def convert_examples_to_features(examples, tokenizer, args, stage=None, model=None, knowledge_tokenizer=None):
    features = []
    logging.info(args.type2label)
    type2label = pd.read_json(args.type2label, orient='index')
    type2label = dict(zip(type2label.index, type2label.loc[:, 0]))
    
    use_tokenizer = knowledge_tokenizer if knowledge_tokenizer is not None else tokenizer
                        
    for example_index, example in enumerate(tqdm(examples, total=len(examples))):
        try:
            cache = []
            
            knowledge_ids, knowledge_mask = process_knowledge(
                example.retrieved_knowledge,
                use_tokenizer,
                max_length=64
            )
            
            for code in [example.bug_func, example.clean_func]:
                executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
                TIMEOUT_SECONDS = 2 
                future = executor.submit(extract_dataflow, code, parsers['java'], 'java')

                try:
                    code_tokens, dfg = future.result(timeout=TIMEOUT_SECONDS)
                    executor.shutdown(wait=False)
                except concurrent.futures.TimeoutError:
                    logging.warning(f"DFG extraction timed out (> {TIMEOUT_SECONDS}s).")
                    executor.shutdown(wait=False)
                    raise TimeoutError("DFG extraction timed out.")
                
                code_tokens = [tokenizer.tokenize('@ ' + x)[1:] if idx != 0 else tokenizer.tokenize(x)
                            for idx, x in enumerate(code_tokens)]

                ori2cur_pos = {}
                ori2cur_pos[-1] = (0, 0)
                for i in range(len(code_tokens)):
                    ori2cur_pos[i] = (ori2cur_pos[i - 1][1], ori2cur_pos[i - 1][1] + len(code_tokens[i]))
                code_tokens = [y for x in code_tokens for y in x]

                # truncating
                #code_tokens = code_tokens[
                            #:args.max_source_length + args.data_flow_length - 2 - min(len(dfg), args.data_flow_length)]
                
                MODEL_LIMIT = 512
                SPECIAL_TOKENS = 3 # [CLS], [SEP], [SEP]
                
                actual_knowledge_len = min(len(knowledge_ids), 64) 
                
                # 2. 获取 DFG 的长度
                dfg_len = min(len(dfg), args.data_flow_length)
                
                max_code_len = MODEL_LIMIT - SPECIAL_TOKENS - dfg_len

                if max_code_len < 10:
                    logging.warning(f"⚠️ Warning: max_code_len is too small ({max_code_len})! Knowledge or DFG is too long.")
                    max_code_len = 10 
                
                # 4. 执行截断
                if len(code_tokens) > max_code_len:
                    code_tokens = code_tokens[:max_code_len]
                bug_tokens = [tokenizer.cls_token] + code_tokens + [tokenizer.sep_token]
                bug_ids = tokenizer.convert_tokens_to_ids(bug_tokens)
                bug_position_ids = [i + tokenizer.pad_token_id + 1 for i in range(len(bug_tokens))]
                target_bug_len = 512  # 强制补齐到完整的 512
                
                # 1. 拼接 DFG (Variables)
                allowable_dfg_len = target_bug_len - len(bug_ids)
                if allowable_dfg_len < 0: allowable_dfg_len = 0 
                
                dfg = dfg[:allowable_dfg_len] 
                
                bug_tokens += [x for x in dfg]
                bug_ids += [tokenizer.unk_token_id for _ in dfg]
                bug_position_ids += [0 for _ in dfg]

                # 2. Padding (填充)
                padding_length = target_bug_len - len(bug_ids)
                if padding_length < 0: padding_length = 0 
                
                bug_position_ids += [tokenizer.pad_token_id] * padding_length
                bug_ids += [tokenizer.pad_token_id] * padding_length
                bug_mask = [1] * len(bug_tokens)   # 真实Token部分设为 1
                bug_mask += [0] * padding_length   # Padding部分设为 0

                # reindex
                reverse_index = {}
                for idx, x in enumerate(dfg):
                    reverse_index[x[1]] = idx
                for idx, x in enumerate(dfg):
                    dfg[idx] = x[:-1] + ([reverse_index[i] for i in x[-1] if i in reverse_index],)
                dfg_to_dfg = [x[-1] for x in dfg]
                dfg_to_code = [ori2cur_pos[x[1]] for x in dfg]
                length = len([tokenizer.cls_token])
                dfg_to_code = [(x[0] + length, x[1] + length) for x in dfg_to_code]
                assert len(bug_ids) == len(bug_position_ids)
                cache.append([
                    bug_tokens, bug_ids, bug_mask, bug_position_ids, dfg_to_code, dfg_to_dfg
                ])
            
            assert len(cache) == 2
            
            code_tokens, _ = extract_dataflow(example.fix_func, parsers['java'], 'java')
            code_tokens = [tokenizer.tokenize('@ ' + x)[1:] if idx != 0 else tokenizer.tokenize(x)
                        for idx, x in enumerate(code_tokens)]
            code_tokens = [y for x in code_tokens for y in x]

            fix_tokens = code_tokens[:args.max_target_length - 2]
            fix_tokens = [tokenizer.cls_token] + fix_tokens + [tokenizer.sep_token]
            fix_ids = tokenizer.convert_tokens_to_ids(fix_tokens)
            fix_mask = [1] * len(fix_ids)
            padding_length = args.max_target_length - len(fix_ids)
            fix_ids += [tokenizer.pad_token_id] * padding_length
            fix_mask += [0] * padding_length
            
            
            bug_item = cache[0]
            clean_item = cache[1]
            
            if example_index < 2:
                logging.info(f"\n{'='*60}")
                logging.info(f"🔍 SAMPLE {example_index} KNOWLEDGE VALIDATION")
                logging.info(f"   Raw text: {str(example.retrieved_knowledge)[:100]}...")
                logging.info(f"   Token IDs (first 10): {knowledge_ids[:10]}")
                logging.info(f"   Decoded tokens: {use_tokenizer.convert_ids_to_tokens(knowledge_ids[:10])}")
                logging.info(f"   Non-PAD count: {sum(1 for i in knowledge_ids if i != use_tokenizer.pad_token_id)}")
                logging.info(f"{'='*60}\n")
                
            features.append(
                InputFeatures(
                    example_index,
                    *bug_item[1:],
                    *clean_item[1:],
                    fix_ids,
                    fix_mask,
                    type2label[example.bug_type],
                    knowledge_ids,  
                    knowledge_mask  
                )
            )
        except Exception as e:

            print(f"\n💥 第 {example_index} 条数据崩溃了！真实报错原因如下：")
            import traceback
            traceback.print_exc()
            exit(1)

            if example_index < 0:
                if stage == 'test':
                    logging.info('** Example **')
                    logging.info("bug_tokens: {}".format([x.replace('\u0120', '_') for x in cache[0][0]]))
                    logging.info("bug_ids: {}".format(' '.join(map(str, cache[0][1]))))
                    logging.info("bug_mask: {}".format(' '.join(map(str, cache[0][2]))))
                    logging.info("bug_position_idx: {}".format(cache[0][3]))
                    logging.info("dfg_to_code: {}".format(' '.join(map(str, cache[0][4]))))
                    logging.info("dfg_to_dfg: {}".format(' '.join(map(str, cache[0][5]))))

                    logging.info("clean_tokens: {}".format([x.replace('\u0120', '_') for x in cache[1][0]]))
                    logging.info("clean_ids: {}".format(' '.join(map(str, cache[1][1]))))
                    logging.info("clean_mask: {}".format(' '.join(map(str, cache[1][2]))))
                    logging.info("clean_position_idx: {}".format(cache[1][3]))
                    logging.info("dfg_to_code: {}".format(' '.join(map(str, cache[1][4]))))
                    logging.info("dfg_to_dfg: {}".format(' '.join(map(str, cache[1][5]))))

                    logging.info("fix_tokens: {}".format([x.replace('\u0120', '_') for x in fix_tokens]))
                    logging.info("fix_ids: {}".format(' '.join(map(str, fix_ids))))
                    logging.info("fix_mask: {}".format(' '.join(map(str, fix_mask))))
                    logging.info("label: {}-{}".format(example.bug_type, type2label[example.bug_type]))
                    pass
        
        except Exception as e:
            logging.warning(f"Skipping example {example_index} (Data Index Unknown) due to error: {e}")
            continue
        
    return features

def process_knowledge(retrieved_knowledge, tokenizer, max_length=120):
    """
    安全增强版：添加完整的验证和异常处理
    """
    try:
        
        if retrieved_knowledge is None or pd.isna(retrieved_knowledge):
            return _get_empty_knowledge(tokenizer, max_length)
        
        knowledge_str = str(retrieved_knowledge).strip()
        if not knowledge_str or knowledge_str.lower() in ['nan', 'none', 'null', '']:
            return _get_empty_knowledge(tokenizer, max_length)
        
    # Step 3: 文本分割 (适配 // Type: ... 格式)
        final_texts = []
                
        if "// Type:" in knowledge_str:
            # 使用非捕获组分割，保留分割符，防止 "// Type:" 丢失
            # 逻辑：按 "// Type:" 分割，提取每一条完整的知识
            parts = re.split(r'(?=// Type:)', knowledge_str)
            # 过滤空字符串并去除首尾空白
            candidates = [p.strip() for p in parts if p.strip()]
            
            if candidates:
  
                final_texts = candidates[:1] 
        
        elif knowledge_str.strip().startswith('['):
            try:
                k_list = json.loads(knowledge_str)
                if isinstance(k_list, list):
                    final_texts = [str(x) for x in k_list[:1]] 
            except:
                final_texts = [knowledge_str]
                
        # 场景 C: 其他纯文本情况
        else:
            # 如果没有明确的分隔符，就假设整体是一条知识
            final_texts = [knowledge_str]
    
        if not final_texts:
            return _get_empty_knowledge(tokenizer, max_length)
        
        # Step 4: Tokenize
        final_text = f" {tokenizer.sep_token} ".join(final_texts)
        tokens = tokenizer.tokenize(final_text)
        
        if len(tokens) > max_length - 2:
            tokens = tokens[:max_length - 2]
        
        knowledge_tokens = [tokenizer.cls_token] + tokens + [tokenizer.sep_token]
        knowledge_ids = tokenizer.convert_tokens_to_ids(knowledge_tokens)
        
        knowledge_ids = tokenizer.convert_tokens_to_ids(knowledge_tokens)
        knowledge_mask = [1] * len(knowledge_ids)
        
        # Step 7: Padding
        padding_length = max_length - len(knowledge_ids)
        if padding_length > 0:
            knowledge_ids += [tokenizer.pad_token_id] * padding_length
            knowledge_mask += [0] * padding_length
        else:
            knowledge_ids = knowledge_ids[:max_length]
            knowledge_mask = knowledge_mask[:max_length]        
        
        return knowledge_ids, knowledge_mask
    
    except Exception as e:
        logging.error(f"❌ process_knowledge failed: {e}")
        import traceback
        traceback.print_exc()
        return _get_empty_knowledge(tokenizer, max_length)


def _get_empty_knowledge(tokenizer, max_length):
    """安全的空白返回"""
    if tokenizer is None:
        cls_id, sep_id, pad_id = 101, 102, 0
    else:
        cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 101
        sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else 102
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    
    knowledge_ids = [cls_id, sep_id] + [pad_id] * (max_length - 2)
    knowledge_mask = [1, 1] + [0] * (max_length - 2)
    
    return knowledge_ids, knowledge_mask


class TextDataset(Dataset):
    def __init__(self, examples, args):
        self.examples = examples
        self.args = args

    def __len__(self):
        return len(self.examples)

    def get_attn_mask(self, bug_ids, bug_position_ids, bug_dfg_to_code, bug_dfg_to_dfg):
        # calculate graph-guided masked
        bug_attn_mask = np.zeros((self.args.max_source_length + self.args.data_flow_length,
                                  self.args.max_source_length + self.args.data_flow_length), dtype=bool)

        # calculate begin index of node and max length of code
        bug_node_index = sum([i > 1 for i in bug_position_ids])
        bug_max_length = sum([i != 1 for i in bug_position_ids])

        # sequence can attend to seqence
        bug_attn_mask[:bug_node_index, :bug_node_index] = True

        # special tokens attend to all tokens
        for idx, i in enumerate(bug_ids):
            if i in [0, 2]:
                bug_attn_mask[idx, :bug_max_length] = True
        # nodes attend to code tokens that are identified from
        for idx, (a, b) in enumerate(bug_dfg_to_code):
            if a < bug_node_index and b < bug_node_index:
                bug_attn_mask[idx + bug_node_index, a:b] = True
                bug_attn_mask[a:b, idx + bug_node_index] = True

        # nodes attends to adjacent nodes
        for idx, nodes in enumerate(bug_dfg_to_dfg):
            row_idx = idx + bug_node_index
            if row_idx >= bug_attn_mask.shape[0]:  # 添加行索引检查
                break
            for a in nodes:
                col_idx = a + bug_node_index
                if col_idx < bug_attn_mask.shape[1]:  
                    bug_attn_mask[row_idx, col_idx] = True

        return bug_attn_mask

    def __getitem__(self, item):
            bug_attn_mask = self.get_attn_mask(
                self.examples[item].bug_ids,
                self.examples[item].bug_position_ids,
                self.examples[item].bug_dfg_to_code,
                self.examples[item].bug_dfg_to_dfg
            )
            clean_attn_mask = self.get_attn_mask(
                self.examples[item].clean_ids,
                self.examples[item].clean_position_ids,
                self.examples[item].clean_dfg_to_code,
                self.examples[item].clean_dfg_to_dfg
            )
            return (
                torch.tensor(self.examples[item].example_id),
                torch.tensor(self.examples[item].bug_ids),
                torch.tensor(self.examples[item].bug_mask),
                torch.tensor(self.examples[item].bug_position_ids),
                torch.tensor(bug_attn_mask),
                torch.tensor(self.examples[item].clean_ids),
                torch.tensor(self.examples[item].clean_mask),
                torch.tensor(self.examples[item].clean_position_ids),
                torch.tensor(clean_attn_mask),
                torch.tensor(self.examples[item].knowledge_ids),     
                torch.tensor(self.examples[item].knowledge_mask),    
                torch.tensor(self.examples[item].fix_ids),
                torch.tensor(self.examples[item].fix_mask),
                torch.tensor(self.examples[item].label)
            )


def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


def get_yaml_data(yaml_file):
    # open yaml
    with open(yaml_file, 'r', encoding="utf-8") as f:
        file_data = f.read()

    config = yaml.load(file_data, Loader=yaml.FullLoader)
    return config


def main():
    
    parser = argparse.ArgumentParser()

    ## Required parameters
    parser.add_argument("--model_type", default=None, type=str, required=False,
                        help="Model type: e.g. roberta")
    parser.add_argument("--model_name_or_path", default=None, type=str, required=False,
                        help="Path to pre-trained model: e.g. roberta-base")
    parser.add_argument("--output_dir", default=None, type=str, required=True,
                        help="The output directory where the model predictions and checkpoints will be written.")

    ## Other parameters
    parser.add_argument("--load_model_path", default=None, type=str,
                        help="Path to trained model: Should contain the .bin files")
    parser.add_argument("--train_filename", default=None, type=str,
                        help="The train filename.")
    parser.add_argument("--dev_filename", default=None, type=str,
                        help="The dev filename.")
    parser.add_argument("--test_filename", default=None, type=str,
                        help="The test filename.")

    parser.add_argument("--config_name", default="", type=str,
                        help="Pretrained config name or path if not the same as model_name")
    parser.add_argument("--tokenizer_name", default="", type=str,
                        help="Pretrained tokenizer name or path if not the same as model_name")
    parser.add_argument("--max_source_length", default=448, type=int,
                        help="The maximum total source sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.")
    parser.add_argument("--max_target_length", default=448, type=int,
                        help="The maximum total target sequence length after tokenization. Sequences longer "
                             "than this will be truncated, sequences shorter will be padded.")
    parser.add_argument("--data_flow_length", default=64, type=int,
                        help="Optional Data Flow input sequence length after tokenization.")
    parser.add_argument("--do_train", action='store_true',
                        help="Whether to run training.")
    parser.add_argument("--do_eval", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_test", action='store_true',
                        help="Whether to run eval on the dev set.")
    parser.add_argument("--do_lower_case", action='store_true',
                        help="Set this flag if you are using an uncased model.")
    parser.add_argument("--no_cuda", action='store_true',
                        help="Avoid using CUDA when available")

    parser.add_argument("--train_batch_size", default=32, type=int,
                        help="Batch size per GPU/CPU for training.")
    parser.add_argument("--eval_batch_size", default=64, type=int,
                        help="Batch size per GPU/CPU for evaluation.")
    parser.add_argument('--gradient_accumulation_steps', type=int, default=1,
                        help="Number of updates steps to accumulate before performing a backward/update pass.")
    parser.add_argument("--learning_rate", default=5e-5, type=float,
                        help="The initial learning rate for Adam.")
    parser.add_argument("--beam_size", default=10, type=int,
                        help="beam size for beam search")
    parser.add_argument("--weight_decay", default=0.0, type=float,
                        help="Weight deay if we apply some.")
    parser.add_argument("--adam_epsilon", default=1e-8, type=float,
                        help="Epsilon for Adam optimizer.")
    parser.add_argument("--max_grad_norm", default=1.0, type=float,
                        help="Max gradient norm.")
    parser.add_argument("--num_train_epochs", default=3, type=int,
                        help="Total number of training epochs to perform.")
    parser.add_argument("--max_steps", default=-1, type=int,
                        help="If > 0: set total number of training steps to perform. Override num_train_epochs.")
    parser.add_argument("--eval_steps", default=-1, type=int,
                        help="")
    parser.add_argument("--train_steps", default=-1, type=int,
                        help="")
    parser.add_argument("--warmup_steps", default=0, type=int,
                        help="Linear warmup over warmup_steps.")
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="For distributed training: local_rank")
    parser.add_argument('--seed', type=int, default=42,
                        help="random seed for initialization")

    parser.add_argument('--num_labels', type=int, default=16,
                        help="num of multiclass")
    parser.add_argument('--config', type=str, default="", required=True,
                        help="config file")
    parser.add_argument('--use_awl', action='store_true')
    parser.add_argument("--use_knowledge", action='store_true',
                        help="Enable RAG-enhanced Knowledge encoder")
    parser.add_argument("--freeze_encoder_layers", default=2, type=int,
                        help="Number of GraphCodeBERT layers to freeze (0=no freeze)")
    parser.add_argument("--eval_with_generation", action='store_true',
                        help="Force generation and xMatch calculation during eval, even in early epochs.")
    parser.add_argument("--skip_generation", action='store_true',
                        help="Skip code generation in test mode to speed up classification metrics.")
    parser.add_argument("--disable_rag_at_test", action='store_true',
                        help="Disable RAG during test (keep model structure intact)")
    parser.add_argument("--resume_from_checkpoint", default=None, type=str,
                    help="Path to checkpoint.pt file to resume training")
    parser.add_argument("--freeze_at_epoch", default=100, type=int,
                        help="Epoch number to freeze classifier and switch to generation-only training")
    parser.add_argument("--frozen_lr", default=2e-5, type=float,
                        help="Learning rate after freezing (typically lower than initial LR)")
    
    # print arguments
    args = parser.parse_args()
    configs = get_yaml_data(args.config)
    args = vars(args)
    for key in configs.keys():
        args[key] = configs[key]
    args = argparse.Namespace(**args)
    logging.info(args)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.do_train:
        log_filename = 'training_log.txt'
    elif args.do_test:
        log_filename = 'test_log.txt'
    else:
        log_filename = 'run_log.txt'  # 其他情况的默认名称
    
    log_file = os.path.join(args.output_dir, log_filename)
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logging.getLogger().addHandler(file_handler)
    logging.info(f"📝 Log file created: {log_file}")
    
    logging.info(f"CUDA available: {torch.cuda.is_available()}")
    logging.info(f"CUDA device count: {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        logging.info(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    # Setup CUDA, GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    args.n_gpu = torch.cuda.device_count()
    logging.info(f'n_gpu: {args.n_gpu}')
    args.device = device

    # Set seed
    set_seed(args.seed)

    if os.path.exists(args.output_dir) is False:
        os.makedirs(args.output_dir)

    config_class, model_class, tokenizer_class = MODEL_CLASSES[args.model_type]
    config = config_class.from_pretrained(args.config_name)
    config.num_labels = args.num_labels
    config.cls_dropout_prob = args.cls_dropout_prob
    tokenizer = tokenizer_class.from_pretrained(args.tokenizer_name)

    # build_model
    encoder = model_class.from_pretrained(args.model_name_or_path, config=config)
    decoder_layer = nn.TransformerDecoderLayer(d_model=config.hidden_size, nhead=config.num_attention_heads)
    decoder = nn.TransformerDecoder(decoder_layer, num_layers=6)
    model = Model(encoder=encoder, decoder=decoder,
                    config=config, beam_size=args.beam_size, max_length=args.max_target_length,
                    sos_id=tokenizer.cls_token_id, eos_id=tokenizer.sep_token_id,
                    use_knowledge=args.use_knowledge,
                    freeze_encoder_layers=args.freeze_encoder_layers
                   )

    if args.load_model_path is not None:
        logging.info(f'reload model from {args.load_model_path}')
        
        # ✅ 【新增】兼容性加载
        try:
            model.load_state_dict(torch.load(args.load_model_path), strict=True)
            logging.info("✅ Model loaded successfully (strict mode)")
        except RuntimeError as e:
            if "Missing key(s)" in str(e) or "Unexpected key(s)" in str(e):
                logging.warning(f"⚠️  Strict loading failed, trying non-strict mode...")
                logging.warning(f"   Error: {e}")
                
                # 加载部分权重（忽略不匹配的层）
                state_dict = torch.load(args.load_model_path)
                model_dict = model.state_dict()

                renamed_dict = {}
                for k, v in state_dict.items():
                    if k.startswith('classifier.knowledge_projector.'):
                        new_k = k.replace('classifier.knowledge_projector.', 'knowledge_projector.')
                        renamed_dict[new_k] = v
                        logging.info(f"   🔄 Renamed: {k} -> {new_k}")
                        if new_k in model_dict:
                            logging.info(f"      ✅ New key exists in model_dict")
                            logging.info(f"      Old shape: {v.shape}, New shape: {model_dict[new_k].shape}")
                        else:
                            logging.error(f"      ❌ New key NOT in model_dict!")
                            # 打印 model_dict 中相关的键
                            knowledge_keys = [k for k in model_dict.keys() if 'knowledge' in k.lower()]
                            logging.error(f"      Available knowledge keys: {knowledge_keys}")
                    else:
                        renamed_dict[k] = v

                filtered_dict = {}
                for k, v in renamed_dict.items():
                    if k in model_dict:
                        if v.shape == model_dict[k].shape:
                            filtered_dict[k] = v
                        else:
                            logging.warning(f"   ⚠️  Shape mismatch: {k} - old: {v.shape}, new: {model_dict[k].shape}")
                
                missing_keys = set(model_dict.keys()) - set(filtered_dict.keys())
                unexpected_keys = set(renamed_dict.keys()) - set(model_dict.keys())
                
                if missing_keys:
                    logging.warning(f"   Missing keys (will use random init): {missing_keys}")
                if unexpected_keys:
                    logging.warning(f"   Unexpected keys (will be ignored): {unexpected_keys}")
                
                model_dict.update(filtered_dict)
                model.load_state_dict(model_dict)
                logging.info(f"✅ Model loaded with {len(filtered_dict)}/{len(model_dict)} layers")
            else:
                raise e

    model.to(device)
    if args.n_gpu > 1:
        model = torch.nn.DataParallel(model)
        logging.info(f"✅ Using DataParallel with {args.n_gpu} GPUs")
        
    actual_model_ref = model.module if hasattr(model, 'module') else model
    knowledge_tokenizer = actual_model_ref.knowledge_tokenizer if args.use_knowledge else tokenizer

    if args.use_knowledge:
        actual_model = model.module if hasattr(model, 'module') else model
        if not hasattr(actual_model, 'knowledge_tokenizer') or actual_model.knowledge_tokenizer is None:
            logging.error("❌ FATAL: use_knowledge=True but knowledge_tokenizer is None!")
            raise RuntimeError("knowledge_tokenizer not initialized")
        logging.info(f"✅ knowledge_tokenizer ready: vocab_size={len(actual_model.knowledge_tokenizer)}")

    
    if args.do_train:
        logging.info('initialize train_dataloader')
        if args.num_labels == 2:
            base_dir = os.path.dirname(args.train_filename) or '.'
            # 使用原文件名作为前缀，避免冲突
            base_name = os.path.basename(args.train_filename).replace('.csv', '')
            pkl_filename = os.path.join(base_dir, f'{base_name}_features_2.pkl')
        else:
            base_dir = os.path.dirname(args.train_filename) or '.'
            base_name = os.path.basename(args.train_filename).replace('.csv', '')
            pkl_filename = os.path.join(base_dir, f'{base_name}_features.pkl')

        if not os.path.exists(pkl_filename):
            train_examples = read_examples(args.train_filename)
            train_features = convert_examples_to_features(train_examples, tokenizer, args, stage='train', model=model, knowledge_tokenizer=knowledge_tokenizer)
            with open(pkl_filename, 'wb') as f:
                pickle.dump(train_features, f)
        else:
            with open(pkl_filename, 'rb') as f:
                train_features = pickle.load(f)
                
                
        train_data = TextDataset(train_features, args)
        
        if len(train_data) == 0:
            raise ValueError("❌ train_data is EMPTY! Check train_features generation.")
        
        train_sampler = RandomSampler(train_data, generator=torch.Generator().manual_seed(42))
        train_dataloader = DataLoader(train_data, sampler=train_sampler,
                                      batch_size=args.train_batch_size // args.gradient_accumulation_steps,
                                      num_workers=0, pin_memory=True, persistent_workers=False)
        # Prepare optimizer and schedule
        no_decay = ['bias', 'LayerNorm.weight']
        optimizer_grouoed_parameters = [
            {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
             'weight_decay': args.weight_decay},
            {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
             'weight_decay': 0.0}
        ]
        optimizer = AdamW(optimizer_grouoed_parameters, lr=args.learning_rate, eps=args.adam_epsilon)
        scheduler = get_linear_schedule_with_warmup(optimizer,
                                                    num_warmup_steps=len(
                                                        train_dataloader) * args.num_train_epochs * 0.1,
                                                    num_training_steps=len(train_dataloader) * args.num_train_epochs)

        if args.resume_from_checkpoint is not None:
            logging.info(f"\n{'='*60}")
            logging.info(f"📂 RESUMING FROM CHECKPOINT")
            logging.info(f"{'='*60}")
            logging.info(f"   Path: {args.resume_from_checkpoint}")
            
            if not os.path.exists(args.resume_from_checkpoint):
                raise FileNotFoundError(f"Checkpoint not found: {args.resume_from_checkpoint}")
            
            if args.resume_from_checkpoint.endswith('.pt'):
                checkpoint = torch.load(args.resume_from_checkpoint, map_location=device, weights_only=False)
                
                # 1. 恢复模型权重
                model_to_load = model.module if hasattr(model, 'module') else model
                try:
                    model_to_load.load_state_dict(checkpoint['model_state_dict'], strict=True)
                    logging.info("   ✅ Model state loaded (strict mode)")
                except RuntimeError as e:
                    logging.warning(f"   ⚠️  Strict loading failed: {e}")
                    logging.warning("   Trying non-strict mode...")
                    
                    state_dict = checkpoint['model_state_dict']
                    model_dict = model_to_load.state_dict()
                    filtered_dict = {k: v for k, v in state_dict.items() 
                                   if k in model_dict and v.shape == model_dict[k].shape}
                    
                    missing = set(model_dict.keys()) - set(filtered_dict.keys())
                    unexpected = set(state_dict.keys()) - set(model_dict.keys())
                    
                    if missing:
                        logging.warning(f"   Missing keys: {list(missing)[:5]}...")
                    if unexpected:
                        logging.warning(f"   Unexpected keys: {list(unexpected)[:5]}...")
                    
                    model_dict.update(filtered_dict)
                    model_to_load.load_state_dict(model_dict)
                    logging.info(f"   ✅ Loaded {len(filtered_dict)}/{len(model_dict)} layers")
                
                # 2. 确定resume的epoch
                start_epoch = checkpoint.get('epoch', 0) + 1
                logging.info(f"   📅 Resuming from epoch {checkpoint.get('epoch', 0)} → starting epoch {start_epoch}")
                
                if start_epoch <= args.freeze_at_epoch:
                    logging.info(f"   🔓 Before freeze point (epoch {args.freeze_at_epoch})")
                    
                    if 'optimizer_state_dict' in checkpoint:
                        try:
                            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                            logging.info("   ✅ Optimizer state restored")
                        except Exception as e:
                            logging.warning(f"   ⚠️  Optimizer restore failed: {e}")
                            logging.warning("   Will use fresh optimizer")
                    
                    if 'scheduler_state_dict' in checkpoint:
                        try:
                            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                            logging.info("   ✅ Scheduler state restored")
                        except Exception as e:
                            logging.warning(f"   ⚠️  Scheduler restore failed: {e}")
                            logging.warning("   Will rebuild scheduler")
                else:
                    # ========== 已过freeze点：特殊处理 ==========
                    logging.info(f"   🔒 After freeze point (epoch {args.freeze_at_epoch})")
                    logging.info("   ⚠️  Skipping scheduler restoration (will be rebuilt)")
                    
                    if 'optimizer_state_dict' in checkpoint:
                        try:
                            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                            for state in optimizer.state.values():
                                if 'momentum_buffer' in state:
                                    state['momentum_buffer'] = None
                            logging.info("   ✅ Optimizer restored (momentum cleared)")
                        except Exception as e:
                            logging.warning(f"   ⚠️  Optimizer restore failed: {e}")
                    
                    logging.info("   ⏭️  Scheduler will be rebuilt at freeze logic")
                
                # 4. 恢复best metrics
                best_loss = checkpoint.get('best_loss', 1e6)
                best_f1 = checkpoint.get('best_f1', 0)
                best_ppl = checkpoint.get('best_ppl', 1e6)
                best_xmatch = checkpoint.get('best_xmatch', 0)
                best_auc_ovo = checkpoint.get('best_auc_ovo', 0)
                best_auc_ovr = checkpoint.get('best_auc_ovr', 0)
                best_gen_loss = checkpoint.get('best_gen_loss', 1e6)
                best_cls_loss = checkpoint.get('best_cls_loss', 1e6)
                
                logging.info(f"\n   📊 Restored Best Metrics:")
                logging.info(f"      F1:      {best_f1:.4f}")
                logging.info(f"      Loss:    {best_loss:.4f}")
                logging.info(f"      PPL:     {best_ppl:.4f}")
                logging.info(f"      xMatch:  {best_xmatch:.4f}")
                
            elif args.resume_from_checkpoint.endswith('.bin'):
                logging.info("   ⚠️  Loading .bin file (model weights only)")
                model_to_load = model.module if hasattr(model, 'module') else model
                
                try:
                    model_to_load.load_state_dict(torch.load(args.resume_from_checkpoint, map_location=device))
                    logging.info("   ✅ Model weights loaded")
                except Exception as e:
                    logging.error(f"   ❌ Failed to load .bin file: {e}")
                    raise
                
                # .bin文件没有训练状态，初始化为默认值
                start_epoch = 0
                best_loss = 1e6
                best_f1 = 0
                best_ppl = 1e6
                best_xmatch = 0  
                best_auc_ovo = 0
                best_auc_ovr = 0
                best_gen_loss = 1e6
                best_cls_loss = 1e6
                logging.info("   ⚠️  Starting from epoch 0 (no training state)")
            else:
                raise ValueError(f"Unsupported checkpoint format: {args.resume_from_checkpoint}")
            
            logging.info(f"{'='*60}\n")
        
        else:
            # ========== 没有resume：初始化为默认值 ==========
            start_epoch = 0
            best_loss = 1e6
            best_f1 = 0
            best_ppl = 1e6
            best_xmatch = 0 
            best_auc_ovo = 0
            best_auc_ovr = 0
            best_gen_loss = 1e6
            best_cls_loss = 1e6
        
        # start training
        logging.info('**** Running training ****')
        logging.info(f'  Num examples = {len(train_features)}')
        logging.info(f'  Batch size = {args.train_batch_size}')
        logging.info(f'  Num epochs = {args.num_train_epochs}')

        logging.info("="*60)
        logging.info("🔍 KNOWLEDGE INJECTION VERIFICATION")
        
        try:
            # 取第一个batch验证
            first_batch = next(iter(train_dataloader))
            first_batch = tuple(t.to(device) for t in first_batch)
            
            # 根据 __getitem__ 的返回顺序解包
            (example_ids, bug_ids, bug_mask, bug_position_ids, bug_attn_mask,
            clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
            knowledge_ids, knowledge_mask,
            fix_ids, fix_mask, labels) = first_batch
            
            # 验证知识编码
            actual_tokenizer = knowledge_tokenizer if knowledge_tokenizer is not None else tokenizer
            
            non_pad_ratio = (knowledge_ids != actual_tokenizer.pad_token_id).float().mean().item()
            logging.info(f"  ✅ Non-PAD ratio: {non_pad_ratio:.2%}")

            # 打印第一个样本的前20个token
            sample_tokens = actual_tokenizer.convert_ids_to_tokens(knowledge_ids[0][:20].cpu().tolist())
            logging.info(f"  ✅ Sample tokens (first 20): {sample_tokens}")

            # 统计整个batch的有效token数量
            valid_tokens_per_sample = (knowledge_ids != actual_tokenizer.pad_token_id).sum(dim=1)
            logging.info(f"  ✅ Valid tokens stats: min={valid_tokens_per_sample.min().item()}, "
                        f"max={valid_tokens_per_sample.max().item()}, "
                        f"mean={valid_tokens_per_sample.float().mean().item():.1f}")
            
 
            if non_pad_ratio < 0.01:
                logging.warning("  ⚠️  WARNING: Knowledge tokens are mostly PAD! Check retrieved_knowledge column!")
            else:
                logging.info("  ✅ Knowledge injection looks good!")
                
        except Exception as e:
            logging.error(f"  ❌ Verification failed: {e}")
        
        logging.info("="*60 + "\n")

        model.train()
        dev_dataset = {}
        nb_tr_examples, nb_tr_steps, tr_loss, global_step = 0, 0, 0, 0
        tr_gen_loss, tr_cls_loss = 0, 0
        
        for epoch in range(start_epoch, args.num_train_epochs):

            if epoch == args.freeze_at_epoch:
                logging.info(f"\n{'='*60}")
                logging.info(f"🔒 FREEZING at Epoch {epoch}")
                
                model_to_freeze = model.module if hasattr(model, 'module') else model
                
                # 1. 冻结分类器
                for param in model_to_freeze.classifier.parameters():
                    param.requires_grad = False
                logging.info("   ✅ Classifier frozen")
                
                # 2. 冻结encoder（除knowledge_fusion_for_generation）
                for name, param in model_to_freeze.encoder.named_parameters():
                    if 'knowledge_fusion_for_generation' not in name:
                        param.requires_grad = False
                
                # 3. 降低学习率
                new_lr = args.frozen_lr
                for param_group in optimizer.param_groups:
                    param_group['lr'] = new_lr
                logging.info(f"   📊 Learning rate updated: {args.learning_rate} → {new_lr}")
                
                # 4. 验证状态
                trainable_params = sum(p.numel() for p in model_to_freeze.parameters() if p.requires_grad)
                total_params = sum(p.numel() for p in model_to_freeze.parameters())
                logging.info(f"   📊 Trainable: {trainable_params:,}/{total_params:,} params ({trainable_params/total_params*100:.1f}%)")
                
                decoder_trainable = sum(p.numel() for p in model_to_freeze.decoder.parameters() if p.requires_grad)
                decoder_total = sum(p.numel() for p in model_to_freeze.decoder.parameters())
                logging.info(f"   ✅ Decoder: {decoder_trainable:,}/{decoder_total:,} params trainable")
                
                trainable_names = [name for name, p in model_to_freeze.named_parameters() if p.requires_grad]
                trainable_modules = set([n.split('.')[0] for n in trainable_names])
                logging.info(f"   📋 Trainable modules: {trainable_modules}")
                logging.info(f"{'='*60}\n")
            
            bar = tqdm(train_dataloader, total=len(train_dataloader))
            for batch in bar:
                batch = tuple(t.to(device) for t in batch)
                (_, bug_ids, bug_mask, bug_position_ids, bug_attn_mask, 
                 clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
                 knowledge_ids, knowledge_mask, 
                 fix_ids, fix_mask, labels) = batch
                
                loss, cls_loss, gen_loss, _, _, awl_params = model(
                    bug_ids, bug_mask, bug_position_ids, bug_attn_mask,
                    clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
                    knowledge_ids, knowledge_mask, 
                    fix_ids, fix_mask, labels, 
                    use_awl=args.use_awl
                )

                if args.n_gpu > 1:
                    loss = loss.mean()
                    cls_loss = cls_loss.mean()
                    gen_loss = gen_loss.mean()
                if awl_params[0].requires_grad:
                    awl_params = [p.detach() for p in awl_params]
                if args.gradient_accumulation_steps > 1:
                    loss = loss / args.gradient_accumulation_steps
                    gen_loss = gen_loss / args.gradient_accumulation_steps
                    cls_loss = cls_loss / args.gradient_accumulation_steps
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)

                tr_loss += loss.item()
                tr_gen_loss += gen_loss.item()
                tr_cls_loss += cls_loss.item()
                train_loss = round(tr_loss * args.gradient_accumulation_steps / (nb_tr_steps + 1), 4)
                train_cls_loss = round(tr_cls_loss * args.gradient_accumulation_steps / (nb_tr_steps + 1), 4)
                train_gen_loss = round(tr_gen_loss * args.gradient_accumulation_steps / (nb_tr_steps + 1), 4)

                bar.set_description(
                    f'epoch: {epoch} loss: {train_loss} cls_loss: {train_cls_loss} gen_loss: {train_gen_loss} awl_params:{awl_params[0].item()} {awl_params[1].item()}')
                nb_tr_examples += bug_ids.size(0)
                nb_tr_steps += 1
                loss.backward()
                if nb_tr_steps % 100 == 0:  # 每10步清理一次
                    torch.cuda.empty_cache()
                                
                if nb_tr_steps % 100 == 0:  # 每 100 个 step 检查一次
                    c_item = cls_loss.item()
                    g_item = gen_loss.item()
                    # 防止除以 0
                    ratio = c_item / g_item if g_item > 1e-9 else 0.0
                    
                    # 定义健康状态图标
                    status = "✅" 
                    if ratio > 10.0: status = "❌ CLS过大"
                    elif ratio < 0.1: status = "❌ GEN过大"
                    
                    logging.info(f"   🔍 Step {nb_tr_steps}: cls={c_item:.4f} | gen={g_item:.4f} | ratio={ratio:.2f} [{status}]")
                if (nb_tr_steps + 1) % args.gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    if epoch < args.freeze_at_epoch:
                        scheduler.step()
                    global_step += 1
            if args.do_eval and epoch in [int(args.num_train_epochs) * (i + 1) // 20 for i in range(20)] + [
                args.num_train_epochs - 1]:
                tr_loss, tr_cls_loss, tr_gen_loss, nb_tr_steps, nb_tr_examples = 0, 0, 0, 0, 0
                if 'dev_loss' in dev_dataset:
                    eval_data = dev_dataset['dev_loss']
                else:
                    if args.num_labels == 2:
                        base_dir = os.path.dirname(args.dev_filename) or '.'
                        base_name = os.path.basename(args.dev_filename).replace('.csv', '')
                        pkl_filename = os.path.join(base_dir, f'{base_name}_features_2.pkl')
                    else:
                        base_dir = os.path.dirname(args.dev_filename) or '.'
                        base_name = os.path.basename(args.dev_filename).replace('.csv', '')
                        pkl_filename = os.path.join(base_dir, f'{base_name}_features.pkl')

                    if not os.path.exists(pkl_filename):
                        eval_examples = read_examples(args.dev_filename)
                        eval_features = convert_examples_to_features(eval_examples, tokenizer, args, stage='dev',model=model,knowledge_tokenizer=knowledge_tokenizer)
                        with open(pkl_filename, 'wb') as f:
                            pickle.dump(eval_features, f)
                    else:
                        with open(pkl_filename, 'rb') as f:
                            eval_features = pickle.load(f)
                    eval_data = TextDataset(eval_features, args)
                    dev_dataset['dev_loss'] = eval_data
                eval_sampler = SequentialSampler(eval_data)
                eval_dataloader = DataLoader(eval_data, sampler=eval_sampler,
                                             batch_size=args.eval_batch_size,
                                             num_workers=0, pin_memory=True, persistent_workers=False)

                logging.info('  ***** Running evaluation *****')
                logging.info(f'  Num examples = {len(eval_features)}')
                logging.info(f'  Batch size = {args.eval_batch_size}')

                # start evaluating model
                model.eval()
                eval_loss, eval_cls_loss, eval_gen_loss = 0, 0, 0
                eval_loss_a, tokens_num = 0, 0
                for batch in eval_dataloader:
                    batch = tuple(t.to(device) for t in batch)
                    _, bug_ids, bug_mask, bug_position_ids, bug_attn_mask, clean_ids, clean_mask, clean_position_ids, clean_attn_mask,knowledge_ids, knowledge_mask, fix_ids, fix_mask, labels = batch

                    with torch.no_grad():
                        loss, cls_loss, gen_loss, loss_a, num, _ = model(bug_ids, bug_mask, bug_position_ids,
                                                                         bug_attn_mask, clean_ids,
                                                                         clean_mask,
                                                                         clean_position_ids, clean_attn_mask, 
                                                                         knowledge_ids, knowledge_mask,
                                                                         fix_ids,
                                                                         fix_mask, labels)
                    eval_loss_a += loss_a.sum().item()
                    tokens_num += num.sum().item()

                    if args.n_gpu > 1:
                        loss = loss.mean()
                        cls_loss = cls_loss.mean()
                        gen_loss = gen_loss.mean()
                    eval_loss += loss.item()
                    eval_cls_loss += cls_loss.item()
                    eval_gen_loss += gen_loss.item()
                # pricing loss of dev dataset
                eval_loss_a = eval_loss_a / tokens_num
                num_batches = len(eval_dataloader)

                result = {'eval_ppl': round(np.exp(eval_gen_loss / num_batches), 5),
                        'global_step': global_step + 1,
                        'train_loss': round(train_loss, 5),
                        'train_cls_loss': round(train_cls_loss, 5),
                        'train_gen_loss': round(train_gen_loss, 5),
                        'eval_loss': round(eval_loss / num_batches, 5),
                        'eval_cls_loss': round(eval_cls_loss / num_batches, 5),
                        'eval_gen_loss': round(eval_gen_loss / num_batches, 5),
                        'eval_loss_a': round(eval_loss_a, 5)
                        }
                logging.info("  ***** Eval results *****")
                for key in sorted(result.keys()):
                    logging.info(f'  {key} = {str(result[key])}')
                logging.info('  ' + '*' * 20)

                # save last checkpoint (每次eval都保存，方便断点续训)
                last_output_dir = os.path.join(args.output_dir, 'checkpoint-last')
                if not os.path.exists(last_output_dir):
                    os.makedirs(last_output_dir)
                
                model_to_save = model.module if hasattr(model, 'module') else model
                
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model_to_save.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'best_loss': best_loss,
                    'best_f1': best_f1,
                    'best_ppl': best_ppl,
                    'best_xmatch': best_xmatch,
                    'best_auc_ovo': best_auc_ovo,
                    'best_auc_ovr': best_auc_ovr,
                    'best_gen_loss': best_gen_loss,
                    'best_cls_loss': best_cls_loss,
                    'current_eval_loss': eval_loss / num_batches,
                    'current_eval_f1': f1 if 'f1' in locals() else 0,
                }
                torch.save(checkpoint, os.path.join(last_output_dir, 'checkpoint.pt'))
                
                # 保留原有的模型权重保存
                output_model_file = os.path.join(last_output_dir, 'pytorch_model.bin')
                torch.save(model_to_save.state_dict(), output_model_file)
                
                logging.info(f"💾 Last checkpoint saved (Epoch {epoch})")
                
                if eval_loss < best_loss:
                    logging.info("  Best Loss:%s", eval_loss)
                    logging.info("  " + "*" * 20)
                    best_loss = eval_loss

                    best_loss_output_dir = os.path.join(args.output_dir, 'checkpoint-best-loss')
                    if not os.path.exists(best_loss_output_dir):
                        os.makedirs(best_loss_output_dir)
                    model_to_save = model.module if hasattr(model, 'module') else model
                    output_model_file = os.path.join(best_loss_output_dir, 'pytorch_model.bin')
                    torch.save(model_to_save.state_dict(), output_model_file)

                    eval_ppl = np.exp(eval_gen_loss / num_batches)
                    if eval_ppl < best_ppl:
                        logging.info(f"  Best PPL: {eval_ppl:.4f}")
                        logging.info("  " + "*" * 20)
                        best_ppl = eval_ppl

                if 'dev_bleu' in dev_dataset:
                    eval_data = dev_dataset['dev_bleu']
                else:
                    if args.num_labels == 2:
                        base_dir = os.path.dirname(args.dev_filename) or '.'
                        base_name = os.path.basename(args.dev_filename).replace('.csv', '')
                        pkl_filename = os.path.join(base_dir, f'{base_name}_features_2.pkl')
                    else:
                        base_dir = os.path.dirname(args.dev_filename) or '.'
                        base_name = os.path.basename(args.dev_filename).replace('.csv', '')
                        pkl_filename = os.path.join(base_dir, f'{base_name}_features.pkl')

                    if not os.path.exists(pkl_filename):
                        eval_examples = read_examples(args.dev_filename)
                        eval_features = convert_examples_to_features(eval_examples, tokenizer, args, stage='dev',model=model, knowledge_tokenizer=knowledge_tokenizer)
                        with open(pkl_filename, 'wb') as f:
                            pickle.dump(eval_features, f)
                    else:
                        with open(pkl_filename, 'rb') as f:
                            eval_features = pickle.load(f)
                    eval_data = TextDataset(eval_features, args)
                    dev_dataset['dev_bleu'] = eval_data

                eval_sampler = SequentialSampler(eval_data)
                eval_dataloader = DataLoader(eval_data, sampler=eval_sampler,
                                             batch_size=args.eval_batch_size,
                                             num_workers=0, pin_memory=True, persistent_workers=False)

                skip_gen_condition = (epoch < args.freeze_at_epoch) and (not args.eval_with_generation)

                if skip_gen_condition:           
                    logging.info(f"\n⏩ FAST EVAL MODE (Epoch {epoch} < Freeze Point {args.freeze_at_epoch})")
                    logging.info("   Skipping generation to speed up training...")
                    
                    model.eval()
                    y_preds = []
                    y_trues = []
                    y_scores = []
                    
                    for batch in tqdm(eval_dataloader, desc="Evaluating (Classification Only)"):
                        batch = tuple(t.to(device) for t in batch)
                        _, bug_ids, bug_mask, bug_position_ids, bug_attn_mask, \
                        clean_ids, clean_mask, clean_position_ids, clean_attn_mask, \
                        knowledge_ids, knowledge_mask, fix_ids, fix_mask, labels = batch
                        
                        with torch.no_grad():
                            cls_prob, _ = model(
                                bug_ids, bug_mask, bug_position_ids, bug_attn_mask,
                                clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
                                knowledge_ids, knowledge_mask,
                                no_inf=True  # ← 关键：跳过生成
                            )
                        
                        values, index = cls_prob.topk(1)
                        y_preds.append(index.reshape(-1).cpu().numpy())
                        y_trues.append(labels.reshape(-1).cpu().numpy())
                        y_scores.append(cls_prob.cpu().numpy())
                    
                    # 计算分类指标
                    y_preds = np.concatenate(y_preds, 0)
                    y_trues = np.concatenate(y_trues, 0)
                    y_scores = np.concatenate(y_scores, 0)
                    
                    recall = recall_score(y_trues, y_preds, average='macro')
                    precision = precision_score(y_trues, y_preds, average='macro')
                    f1 = f1_score(y_trues, y_preds, average='macro')
                    
                    if len(np.unique(y_trues)) == args.num_labels:
                        try:
                            auc_ovo = roc_auc_score(y_trues, y_scores, multi_class='ovo')
                            auc_ovr = roc_auc_score(y_trues, y_scores, multi_class='ovr')
                        except:
                            auc_ovo = 0
                            auc_ovr = 0
                    else:
                        auc_ovo = 0
                        auc_ovr = 0
                    
                    logging.info("  ***** Eval results (Classification Only) *****")
                    result = {
                        "eval_recall": float(recall),
                        "eval_precision": float(precision),
                        "eval_f1": float(f1),
                        "eval_auc_ovo": float(auc_ovo),
                        "eval_auc_ovr": float(auc_ovr)
                    }
                    for key in sorted(result.keys()):
                        logging.info(f"  {key} = {round(result[key], 4)}")
                    logging.info("  " + "*" * 20)
                    
                    # 更新best_f1
                    if f1 > best_f1:
                        logging.info(f"  Best F1: {f1:.4f}")
                        logging.info("  " + "*" * 20)
                        best_f1 = f1
                        
                        output_dir = os.path.join(args.output_dir, 'checkpoint-best-f1')
                        if not os.path.exists(output_dir):
                            os.makedirs(output_dir)
                        
                        model_to_save = model.module if hasattr(model, 'module') else model
                        
                        # 保存完整checkpoint
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': model_to_save.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_loss': best_loss,
                            'best_f1': best_f1,
                            'best_ppl': best_ppl,
                            'best_xmatch': best_xmatch,
                            'best_auc_ovo': best_auc_ovo,
                            'best_auc_ovr': best_auc_ovr,
                            'best_gen_loss': best_gen_loss,
                            'best_cls_loss': best_cls_loss,
                        }
                        torch.save(checkpoint, os.path.join(output_dir, 'checkpoint.pt'))
                        torch.save(model_to_save.state_dict(), os.path.join(output_dir, 'pytorch_model.bin'))
                    
                    # 计算threshold（即使不生成也需要，用于test时）
                    defect_probs = 1 - y_scores[:, 0]
                    binary_true = (y_trues > 0).astype(int)
                    
                    best_threshold = 0.5
                    best_f1_threshold = 0
                    for thr in np.arange(0.5, 0.995, 0.01):
                        preds_thr = (defect_probs > thr).astype(int)
                        f1_thr = f1_score(binary_true, preds_thr)
                        if f1_thr > best_f1_threshold:
                            best_f1_threshold = f1_thr
                            best_threshold = thr
                    
                    logging.info(f"✅ Optimal threshold: {best_threshold:.3f} (F1={best_f1_threshold:.4f})")
                    
                    threshold_file = os.path.join(args.output_dir, 'best_threshold.txt')
                    with open(threshold_file, 'w') as f:
                        f.write(f"{best_threshold}\n")
                
                else:
                    logging.info(f"\n🔍 FULL EVAL MODE (Epoch {epoch} >= Freeze Point {args.freeze_at_epoch})")
                    logging.info("   Running classification + generation...")
                    
                    model.eval()
                    y_preds = []
                    y_trues = []
                    y_scores = []
                    p = []  # 保存生成的代码
                    o = []  # 保存gold代码
                    
                    for batch in tqdm(eval_dataloader, desc="Evaluating (Full Mode)"):
                        batch = tuple(t.to(device) for t in batch)
                        _, bug_ids, bug_mask, bug_position_ids, bug_attn_mask, \
                        clean_ids, clean_mask, clean_position_ids, clean_attn_mask, \
                        knowledge_ids, knowledge_mask, fix_ids, fix_mask, labels = batch
                        
                        with torch.no_grad():
                            # 启用beam search生成
                            cls_prob, preds = model(
                                bug_ids, bug_mask, bug_position_ids, bug_attn_mask,
                                clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
                                knowledge_ids, knowledge_mask,
                                no_inf=False  # ← 关键：生成代码
                            )
                        
                        values, index = cls_prob.topk(1)
                        y_preds.append(index.reshape(-1).cpu().numpy())
                        y_trues.append(labels.reshape(-1).cpu().numpy())
                        y_scores.append(cls_prob.cpu().numpy())
                    
                        o.append(fix_ids)
                        
                        if preds is not None:
                            for pred in preds:
                                t = pred[0].cpu().numpy()
                                t = list(t)
                                if tokenizer.sep_token_id in t:
                                    t = t[:t.index(tokenizer.sep_token_id)]
                                text = tokenizer.decode(t, clean_up_tokenization_spaces=False, skip_special_tokens=True)
                                p.append(text.strip())
                        else:
                            p.extend([''] * bug_ids.size(0))
                                    
                    # 计算分类指标
                    y_preds = np.concatenate(y_preds, 0)
                    y_trues = np.concatenate(y_trues, 0)
                    y_scores = np.concatenate(y_scores, 0)
                    
                    recall = recall_score(y_trues, y_preds, average='macro')
                    precision = precision_score(y_trues, y_preds, average='macro')
                    f1 = f1_score(y_trues, y_preds, average='macro')
                    
                    if len(np.unique(y_trues)) == args.num_labels:
                        try:
                            auc_ovo = roc_auc_score(y_trues, y_scores, multi_class='ovo')
                            auc_ovr = roc_auc_score(y_trues, y_scores, multi_class='ovr')
                        except:
                            auc_ovo = 0
                            auc_ovr = 0
                    else:
                        auc_ovo = 0
                        auc_ovr = 0
                    
                    xmatch = 0.0
                    xmatch_count = 0
                    
                    # 检查是否有gold代码
                    if isinstance(o, list) and len(o) > 0:
                        o = torch.cat(o, 0)
                    
                    if len(p) > 0 and len(p) == len(y_trues):
                        accs = []
                        for i in range(len(y_trues)):
                            try:
                                # 处理Gold代码
                                t = o[i].cpu().numpy() if torch.is_tensor(o[i]) else o[i]
                                t = list(t)
                                if tokenizer.sep_token_id in t:
                                    t = t[1:t.index(tokenizer.sep_token_id)]  # 跳过CLS
                                gold_text = tokenizer.decode(t, clean_up_tokenization_spaces=False, skip_special_tokens=True)
                                
                                # 比较
                                accs.append(p[i] == gold_text)
                            except Exception as e:
                                logging.warning(f"⚠️ Error computing xMatch for sample {i}: {e}")
                                accs.append(False)
                        
                        xmatch = round(np.mean(accs) * 100, 4)
                        xmatch_count = sum(accs)
                        logging.info(f"  ✅ eval_xmatch = {xmatch}%  ({xmatch_count} / {len(accs)})")
                    else:
                        logging.warning(f"  ⚠️ Cannot compute xMatch: len(p)={len(p)}, len(y_trues)={len(y_trues)}")
                        if len(p) == 0:
                            logging.warning("     Reason: No predictions generated (preds was None)")
                    
                    logging.info("  ***** Full Evaluation Results *****")
                    result = {
                        "eval_recall": float(recall),
                        "eval_precision": float(precision),
                        "eval_f1": float(f1),
                        "eval_auc_ovo": float(auc_ovo),
                        "eval_auc_ovr": float(auc_ovr),
                        "eval_xmatch": float(xmatch) 
                    }
                    for key in sorted(result.keys()):
                        logging.info(f"  {key} = {round(result[key], 4)}")
                    logging.info("  " + "*" * 20)

   

                    if xmatch > best_xmatch:
                        best_xmatch = xmatch
                        logging.info(f"  🎯 New best xMatch: {best_xmatch}%")
                        logging.info("  " + "*" * 20)
                        
                        best_xmatch_output_dir = os.path.join(args.output_dir, 'checkpoint-best-xmatch')
                        if not os.path.exists(best_xmatch_output_dir):
                            os.makedirs(best_xmatch_output_dir)
                        
                        model_to_save = model.module if hasattr(model, 'module') else model
                        
                        # 保存完整checkpoint
                        
                        torch.save(model_to_save.state_dict(), os.path.join(best_xmatch_output_dir, 'pytorch_model.bin'))
                        
                        logging.info(f"💾 Best xMatch model saved to: {best_xmatch_output_dir}")
                        logging.info("  " + "*" * 20)
                    
                    # 更新best_f1
                    if f1 > best_f1:
                        logging.info(f"  Best F1: {f1:.4f}")
                        logging.info("  " + "*" * 20)
                        best_f1 = f1
                        
                        output_dir = os.path.join(args.output_dir, 'checkpoint-best-f1')
                        if not os.path.exists(output_dir):
                            os.makedirs(output_dir)
                        
                        model_to_save = model.module if hasattr(model, 'module') else model
                        
                        # 保存完整checkpoint
                        checkpoint = {
                            'epoch': epoch,
                            'model_state_dict': model_to_save.state_dict(),
                            'optimizer_state_dict': optimizer.state_dict(),
                            'scheduler_state_dict': scheduler.state_dict(),
                            'best_loss': best_loss,
                            'best_f1': best_f1,
                            'best_ppl': best_ppl,
                            'best_xmatch': best_xmatch,
                            'best_auc_ovo': best_auc_ovo,
                            'best_auc_ovr': best_auc_ovr,
                            'best_gen_loss': best_gen_loss,
                            'best_cls_loss': best_cls_loss,
                        }
                        torch.save(checkpoint, os.path.join(output_dir, 'checkpoint.pt'))
                        torch.save(model_to_save.state_dict(), os.path.join(output_dir, 'pytorch_model.bin'))
                    
                    # 计算threshold
                    logging.info("\n🔍 Searching optimal threshold on validation set...")
                    defect_probs = 1 - y_scores[:, 0]
                    binary_true = (y_trues > 0).astype(int)
                    
                    best_threshold = 0.5
                    best_f1_threshold = 0
                    for thr in np.arange(0.5, 0.995, 0.01):
                        preds_thr = (defect_probs > thr).astype(int)
                        f1_thr = f1_score(binary_true, preds_thr)
                        if f1_thr > best_f1_threshold:
                            best_f1_threshold = f1_thr
                            best_threshold = thr
                    
                    logging.info(f"✅ Optimal threshold: {best_threshold:.3f} (F1={best_f1_threshold:.4f})")
                    
                    threshold_file = os.path.join(args.output_dir, 'best_threshold.txt')
                    with open(threshold_file, 'w') as f:
                        f.write(f"{best_threshold}\n")
                    logging.info(f"💾 Threshold saved to: {threshold_file}")
                
                logging.info(f"\n{'='*60}")
                logging.info(f"📊 EPOCH {epoch} SUMMARY")
                logging.info(f"{'='*60}")
                logging.info(f"  Train Loss: {train_loss:.4f} (cls={train_cls_loss:.4f}, gen={train_gen_loss:.4f})")
                logging.info(f"  Eval  Loss: {eval_loss/num_batches:.4f} (cls={eval_cls_loss/num_batches:.4f}, gen={eval_gen_loss/num_batches:.4f})")
                logging.info(f"  Eval  PPL:  {np.exp(eval_gen_loss/num_batches):.4f}")
                logging.info(f"  Eval  F1:   {f1:.4f} (P={precision:.4f}, R={recall:.4f})")
                logging.info(f"  Eval  AUC:  ovo={auc_ovo:.4f}, ovr={auc_ovr:.4f}")
                logging.info(f"  Best  F1:   {best_f1:.4f} | Best Loss: {best_loss:.4f}")
                logging.info(f"{'='*60}\n")
                
                if epoch == args.freeze_at_epoch:
                    freeze_point_dir = os.path.join(args.output_dir, 'checkpoint-freeze-point')
                    if not os.path.exists(freeze_point_dir):
                        os.makedirs(freeze_point_dir)
                    
                    model_to_save = model.module if hasattr(model, 'module') else model
                    
                    checkpoint = {
                        'epoch': epoch,
                        'model_state_dict': model_to_save.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'scheduler_state_dict': scheduler.state_dict(),
                        'best_loss': best_loss,      
                        'best_f1': best_f1,           
                        'best_ppl': best_ppl,         
                        'best_xmatch': best_xmatch,   
                        'best_auc_ovo': best_auc_ovo,
                        'best_auc_ovr': best_auc_ovr,
                        'best_gen_loss': best_gen_loss,
                        'best_cls_loss': best_cls_loss,
                    }
                    
                    output_checkpoint_file = os.path.join(freeze_point_dir, 'checkpoint.pt')
                    torch.save(checkpoint, output_checkpoint_file)
                    
                    logging.info(f"\n{'='*60}")
                    logging.info(f"💾 FREEZE POINT CHECKPOINT SAVED")
                    logging.info(f"   Location: {freeze_point_dir}")
                    logging.info(f"   Epoch: {epoch}")
                    logging.info(f"   F1: {best_f1:.4f}")
                    logging.info(f"   Loss: {best_loss:.4f}")
                    logging.info(f"   PPL: {best_ppl:.4f}")
                    logging.info(f"   xMatch: {best_xmatch:.4f}")
                    logging.info(f"   💡 Use this to resume frozen training from epoch {epoch+1}")
                    logging.info(f"{'='*60}\n")
                
                model.train()


    if args.do_test:
        files = []
        if args.test_filename is not None:
            files.append(args.test_filename)
        #if args.dev_filename is not None:
        #    files.append(args.dev_filename)
        for idx, file in enumerate(files):
            logging.info(f'Test file: {file}')
            eval_examples = read_examples(file)
            # eval_examples = random.sample(eval_examples, min(16, len(eval_examples)))
            eval_features = convert_examples_to_features(eval_examples, tokenizer, args, stage='test', model=model, knowledge_tokenizer=knowledge_tokenizer)
            eval_data = TextDataset(eval_features, args)

            eval_sampler = SequentialSampler(eval_data)
            eval_dataloader = DataLoader(eval_data, sampler=eval_sampler,
                                         batch_size=args.eval_batch_size,
                                         num_workers=0, pin_memory=True,persistent_workers=False)

            model.eval()
            y_preds = []
            y_trues = []
            y_scores = []
            o_bug = []
            o = []
            p = []
            all_examples_ids = []
            logging.info('  ***** Running test *****')
            logging.info(f'  Num examples = {len(eval_examples)}')
            logging.info(f'  Batch size = {args.eval_batch_size}')
            for batch in tqdm(eval_dataloader, total=len(eval_dataloader)):
                batch = tuple(t.to(device) for t in batch)
                example_ids, bug_ids, bug_mask, bug_position_ids, bug_attn_mask, clean_ids, clean_mask, clean_position_ids, clean_attn_mask,knowledge_ids, knowledge_mask, fix_ids, fix_mask, labels = batch

                if args.disable_rag_at_test:
                    pad_id = tokenizer.pad_token_id
                    knowledge_ids = torch.full_like(knowledge_ids, pad_id)
                    knowledge_mask = torch.zeros_like(knowledge_mask)
                    logging.info(f"⭕ RAG disabled at test time")
                
                with torch.no_grad():

                    cls_prob, preds = model(bug_ids, bug_mask, bug_position_ids, bug_attn_mask, clean_ids, clean_mask,
                                            clean_position_ids, clean_attn_mask, knowledge_ids, knowledge_mask, 
                                            no_inf=args.skip_generation)
                
                values, index = cls_prob.topk(1)
                y_scores.append(cls_prob.cpu().numpy())
                y_preds.append(index.reshape(-1).cpu().numpy())
                y_trues.append(labels.cpu().numpy())
                o.append(fix_ids)
                o_bug.append(bug_ids)
                all_examples_ids.append(example_ids.cpu().numpy())

                if preds is not None:
                    for pred in preds:
                        t = pred[0].cpu().numpy()
                        t = list(t)
                        if tokenizer.sep_token_id in t:
                            t = t[:t.index(tokenizer.sep_token_id)]
                        text = tokenizer.decode(t, clean_up_tokenization_spaces=False, skip_special_tokens=True)
                        p.append(text.strip())
                else:
                    #  如果没有生成，填充空字符串保持对齐
                    p.extend([''] * bug_ids.size(0))

            model.train()

            y_scores_np = np.concatenate(y_scores, 0)
            defect_probs = 1 - y_scores_np[:, 0]
            
            #  从文件加载阈值
            threshold_file = os.path.join(args.output_dir, 'best_threshold.txt')
            if os.path.exists(threshold_file):
                with open(threshold_file, 'r') as f:
                    best_threshold = float(f.read().strip())
                logging.info(f"✅ Loaded threshold from file: {best_threshold:.3f}")
            else:
                best_threshold = 0.5  # 默认值
                logging.warning(f"⚠️  Threshold file not found, using default: {best_threshold:.3f}")

            need_repair = defect_probs > best_threshold
            logging.info(f"🎯 Using threshold {best_threshold:.3f}")
            logging.info(f"   {np.sum(need_repair)}/{len(need_repair)} samples classified as Bug (need repair)")
            logging.info(f"   {np.sum(~need_repair)}/{len(need_repair)} samples classified as Clean (no repair)")
            
            y_preds = np.concatenate(y_preds, 0)
            y_trues = np.concatenate(y_trues, 0)
            y_scores = np.concatenate(y_scores, 0)
            all_examples_ids = np.concatenate(all_examples_ids, 0)

            # 生成带阈值的预测：need_repair=False → 强制为0(Clean)，True → 保留argmax的多类标签
            # 完整的阈值应用逻辑 (修复只能降级不能升级的 Bug)
            y_preds_with_threshold = y_preds.copy()

            # 1. 降级：如果低于阈值，强制设为 0 (Clean)
            y_preds_with_threshold[~need_repair] = 0

            # 2. 升级：如果超过阈值，但 Argmax 原本判断为 0，我们需要把它纠正为概率最大的缺陷类别
            defect_only_scores = y_scores_np.copy()
            defect_only_scores[:, 0] = -1.0 # 屏蔽 Clean 类的概率
            best_defect_class = defect_only_scores.argmax(axis=1) # 找出最可能的缺陷类型

            upgrade_mask = need_repair & (y_preds == 0)
            y_preds_with_threshold[upgrade_mask] = best_defect_class[upgrade_mask]

            logging.info(np.unique(y_preds))
            logging.info(np.unique(y_trues))

            # 原始argmax指标（保留用于对比）
            recall_orig = recall_score(y_trues, y_preds, average='macro')
            precision_orig = precision_score(y_trues, y_preds, average='macro')
            f1_orig = f1_score(y_trues, y_preds, average='macro')

            # 带阈值的指标（真正的结果）
            recall = recall_score(y_trues, y_preds_with_threshold, average='macro')
            precision = precision_score(y_trues, y_preds_with_threshold, average='macro')
            f1 = f1_score(y_trues, y_preds_with_threshold, average='macro')
            recall_w = recall_score(y_trues, y_preds_with_threshold, average='weighted')
            precision_w = precision_score(y_trues, y_preds_with_threshold, average='weighted')
            f1_w = f1_score(y_trues, y_preds_with_threshold, average='weighted')

            logging.info(f"\n📊 Multiclass Metrics Comparison:")
            logging.info(f"  Original (argmax):   P={precision_orig:.4f}, R={recall_orig:.4f}, F1={f1_orig:.4f}")
            logging.info(f"  With threshold:      P={precision:.4f}, R={recall:.4f}, F1={f1:.4f}")
            
            b_y_preds_threshold = (need_repair).astype(int)  # ← 用阈值过滤后的结果
            b_y_preds = [0 if i == 0 else 1 for i in y_preds]  # ← 保留原始argmax结果对比
            b_y_trues = [0 if i == 0 else 1 for i in y_trues]
            b_y_scores = [1 - i[0] for i in y_scores]
            
            if len(np.unique(b_y_trues)) == 2:
                b_recall_orig = recall_score(b_y_trues, b_y_preds)
                b_precision_orig = precision_score(b_y_trues, b_y_preds)
                b_f1_orig = f1_score(b_y_trues, b_y_preds)
                
                b_recall = recall_score(b_y_trues, b_y_preds_threshold)
                b_precision = precision_score(b_y_trues, b_y_preds_threshold)
                b_f1 = f1_score(b_y_trues, b_y_preds_threshold)
                b_auc = roc_auc_score(b_y_trues, b_y_scores)
                
                logging.info("\n🔍 Binary Classification Comparison:")
                logging.info(f"  Original (argmax):  P={b_precision_orig:.4f}, R={b_recall_orig:.4f}, F1={b_f1_orig:.4f}")
                logging.info(f"  With threshold:     P={b_precision:.4f}, R={b_recall:.4f}, F1={b_f1:.4f}")
            else:
                b_recall = 0
                b_precision = 0
                b_f1 = 0
                b_auc = 0
            if len(np.unique(y_trues)) == args.num_labels:
                try:
                    auc_ovo = roc_auc_score(y_trues, y_scores, multi_class='ovo')
                    auc_ovr = roc_auc_score(y_trues, y_scores, multi_class='ovr')
                    auc_ovo_w = roc_auc_score(y_trues, y_scores, multi_class='ovo', average='weighted')
                    auc_ovr_w = roc_auc_score(y_trues, y_scores, multi_class='ovr', average='weighted')
                except Exception as e:
                    logging.info('compute auc error')
                    logging.error(e)
                    logging.info((y_trues.shape, y_scores.shape))
                    auc_ovr = 0
                    auc_ovo = 0
                    auc_ovo_w = 0
                    auc_ovr_w = 0
            else:
                auc_ovr = 0
                auc_ovo = 0
                auc_ovo_w = 0
                auc_ovr_w = 0

            logging.info("  ***** Test results *****")

            result = {
                "eval_recall": float(recall),
                "eval_precision": float(precision),
                "eval_f1": float(f1),
                "eval_auc_ovo": float(auc_ovo),
                "eval_auc_ovr": float(auc_ovr),
                "eval_auc_ovo_w": float(auc_ovo_w),
                "eval_auc_ovr_w": float(auc_ovr_w),
                "eval_binary_recall": float(b_recall),
                "eval_binary_precision": float(b_precision),
                "eval_binary_f1": float(b_f1),
                "eval_binary_auc": float(b_auc),
                "eval_recall_w": float(recall_w),
                "eval_precision_w": float(precision_w),
                "eval_f1_w": float(f1_w),
            }

            for key in sorted(result.keys()):
                logging.info("  %s = %s", key, str(round(result[key], 4)))
            logging.info("  " + "*" * 20)

            
            # detailed classification
            type2label = pd.read_json(args.type2label, orient='index')
            label2type = dict(zip(type2label.loc[:, 0], type2label.index))
            df_data = []
            for i, j in zip(y_preds, y_trues):
                if i == j:
                    # print(label2type[i])
                    df_data.append(label2type[i])
            from collections import Counter
            counter = Counter(df_data)
            print(counter)

            
            predictions = []
            accs = []

            logging.info(f"📝 Writing classification results to files...")
            with open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.y_true'), 'w') as f2, \
                 open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.y_pred'), 'w') as f3, \
                 open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.y_pred_threshold'), 'w') as f3t, \
                 open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.y_score'), 'w') as f4, \
                 open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.example_id'), 'w') as f6:
                
                for i in range(len(y_trues)):
                    f2.write(str(y_trues[i]) + '\n')
                    f3.write(str(y_preds[i]) + '\n')                        
                    f3t.write(str(y_preds_with_threshold[i]) + '\n')        
                    # 🔧 Fix: 多类概率用空格分隔，便于后续解析
                    f4.write(' '.join(map(str, y_scores[i])) + '\n')
                    f6.write(str(all_examples_ids[i]) + '\n')
            
            logging.info(f"✅ Classification results written: {len(y_trues)} samples")
            
            if len(p) > 0 and len(p) == len(y_trues):
                logging.info(f"📝 Computing xMatch metrics...")
                
                # 确保tensor已经concat
                if isinstance(o, list) and len(o) > 0:
                    o = torch.cat(o, 0)
                if isinstance(o_bug, list) and len(o_bug) > 0:
                    o_bug = torch.cat(o_bug, 0)
                
                # 统计变量
                accs_all = []          
                accs_pipeline = []     
                accs_global = []        
                
                # 分类统计（基于阈值修正后的预测）
                num_defects = sum(y_trues > 0)
                num_clean = sum(y_trues == 0)
                correct_cls_defect = sum((y_preds_with_threshold == y_trues) & (y_trues > 0))
                
                # 写入文件
                with open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.output'), 'w') as f, \
                     open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.gold'), 'w') as f1, \
                     open(os.path.join(args.output_dir, f'{os.path.basename(file).split(".")[0]}.bug'), 'w') as f5:
                    
                    for i in range(len(y_trues)):
                        try:
                            # 1. 解码 Gold 代码 (正确答案)
                            t = o[i].cpu().numpy() if torch.is_tensor(o[i]) else o[i]
                            t = list(t)
                            if tokenizer.sep_token_id in t:
                                t = t[1:t.index(tokenizer.sep_token_id)]
                            gold_text = tokenizer.decode(t, clean_up_tokenization_spaces=False, skip_special_tokens=True).strip()
                            
                            # 2. 解码 Bug 代码 (原始输入)
                            t_bug = o_bug[i].cpu().numpy() if torch.is_tensor(o_bug[i]) else o_bug[i]
                            t_bug = list(t_bug)
                            if tokenizer.sep_token_id in t_bug:
                                t_bug = t_bug[1:t_bug.index(tokenizer.sep_token_id)]
                            bug_text = tokenizer.decode(t_bug, clean_up_tokenization_spaces=False, skip_special_tokens=True).strip()
                            
                            # 3. 获取生成模型预测的代码
                            pred_text = p[i].strip() if p[i] else ""
                            
                            # ---------------- 指标计算核心 ----------------
                            
                            # A. 基础生成匹配 (xMatch all)
                            is_gen_match = (pred_text == gold_text)
                            accs_all.append(is_gen_match)
                            
                            # B. Pipeline xMatch (只关心分类正确的缺陷)
                            if (y_preds_with_threshold[i] == y_trues[i]) and (y_trues[i] > 0):
                                accs_pipeline.append(is_gen_match)
                                
                            # C. Global xMatch (系统级全样本评估)                            
                            final_system_code = pred_text if y_preds_with_threshold[i] >0 else bug_text
                            is_global_match = (final_system_code == gold_text)
                            accs_global.append(is_global_match)
                            
                            # 写入文件
                            f.write(pred_text + '\n')
                            f1.write(gold_text + '\n')
                            f5.write(bug_text + '\n')
                        
                        except Exception as e:
                            logging.warning(f"⚠️ Error processing sample {i}: {e}")
                            f.write('\n')
                            f1.write('\n')
                            f5.write('\n')
                            accs_all.append(False)
                            accs_global.append(False)
                
                # 计算统计值
                xmatch_all = round(np.mean(accs_all) * 100, 4)
                xmatch_pipeline = round(np.mean(accs_pipeline) * 100, 4) if accs_pipeline else 0.0
                xmatch_global = round(np.mean(accs_global) * 100, 4) 
                
                # Overall计算
                overall_on_defects = round(sum(accs_pipeline) / max(num_defects, 1) * 100, 4)
                
                # 输出结果
                logging.info(f"\n{'='*60}")
                logging.info(f"Dataset: {len(y_trues)} samples ({num_defects} defects, {num_clean} clean)")
                logging.info(f"Correctly classified defects: {correct_cls_defect}/{num_defects} ({correct_cls_defect/max(num_defects,1)*100:.1f}%)")
                logging.info(f"")
                logging.info(f"xMatch (all gen):      {xmatch_all}%  (Raw generation accuracy)")
                logging.info(f"xMatch (pipeline):     {xmatch_pipeline}%  (Repair acc on correctly detected defects) [Paper: 48.7%]")
                logging.info(f"Overall (on defects):  {overall_on_defects}%  (Recall of repair system) [Paper: 15.8%]")
                logging.info(f"")
                logging.info(f"🔥 Global xMatch:      {xmatch_global}%  ({sum(accs_global)}/{len(accs_global)})")
                logging.info(f"   (System Accuracy on ALL samples including Clean ones)")
                logging.info(f"{'='*60}\n")
                
                logging.info(f"✅ Generation results written: {len(accs_all)} samples")
            
            else:
                logging.warning(f"⚠️ Cannot compute xMatch:")
                logging.warning(f"   len(p) = {len(p)}, len(y_trues) = {len(y_trues)}")
                if len(p) == 0:
                    logging.warning("   Reason: No predictions generated")
                elif len(p) != len(y_trues):
                    logging.warning(f"   Reason: Length mismatch")
                
                if args.skip_generation:
                    logging.info("   ℹ️  This is expected when --skip_generation is enabled")
  

if __name__ == '__main__':
    
    main()
