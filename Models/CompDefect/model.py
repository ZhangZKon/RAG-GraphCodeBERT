import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
from transformers import BertModel, BertConfig
from utils.myLogger import logging


class ClassificationHead(nn.Module):
    """Head for CompDefect classification task with optional Knowledge fusion."""

    def __init__(self, config, use_knowledge=False):
        super(ClassificationHead, self).__init__()
        self.use_knowledge = use_knowledge
        
        # ✅ 正确的融合维度计算
        if use_knowledge:
            fusion_input_dim = config.hidden_size * 3 + 2  # Bug(768) + Knw(768) + Clean(768) + NTN(2)
        else:
            fusion_input_dim = config.hidden_size * 2 + 2
        
        self.dense = nn.Linear(fusion_input_dim, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.out_proj = nn.Linear(config.hidden_size, config.num_labels)

        # neural network tensor
        self.W_nn_tensor_one = nn.Linear(config.hidden_size, config.hidden_size)
        self.W_nn_tensor_two = nn.Linear(config.hidden_size, config.hidden_size)
        self.V_nn_tensor = nn.Linear(config.hidden_size * 2, 2)

    def neural_network_tensor_layer(self, inputs1, inputs2):
        b = inputs1.size(0)
        output_one = self.W_nn_tensor_one(inputs1)
        output_one = torch.mul(output_one, inputs2)
        output_one = torch.sum(output_one, dim=1).view(b, 1)

        output_two = self.W_nn_tensor_two(inputs1)
        output_two = torch.mul(output_two, inputs2)
        output_two = torch.sum(output_two, dim=1).view(b, 1)

        W_output = torch.cat((output_one, output_two), dim=1)
        code = torch.cat((inputs1, inputs2), dim=1)
        V_output = self.V_nn_tensor(code)
        return F.relu(W_output + V_output)
        
    def forward(self, features, knowledge_embedding=None):
        x = features[:, 0, :]
        hidden_size = x.size(-1)
        x_reshaped = x.reshape(-1, 2, hidden_size)
        h_bug = x_reshaped[:, 0, :]
        h_clean = x_reshaped[:, 1, :]
        ntn = self.neural_network_tensor_layer(h_bug, h_clean)
        
        # 🔥 强制维度对齐
        if self.use_knowledge:
            if knowledge_embedding is not None and knowledge_embedding.abs().sum() > 1e-6:
                h_knowledge = knowledge_embedding
            else:
                h_knowledge = torch.zeros_like(h_bug)
            
            x = torch.cat((h_bug, h_knowledge, h_clean, ntn), dim=1)
        else:
            x = torch.cat((h_bug, h_clean, ntn), dim=1)
        
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        y = x
        x = self.dropout(x)
        x = self.out_proj(x)
        
        return x, y


class CompDefect(nn.Module):
    """
    Build CompDefect model with RAG-enhanced Knowledge encoder.
    [Final Version: Hard Truncation + Zero Padding + Pure Concatenation]
    """

    def __init__(self, encoder, decoder, config, beam_size=None, max_length=None, 
                 sos_id=None, eos_id=None, use_knowledge=False, freeze_encoder_layers=2):
        super(CompDefect, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        
        # ========== Knowledge编码器 ==========
        self.use_knowledge = use_knowledge

        if use_knowledge:
            logging.info("🔥 Initializing BERT-tiny for Knowledge encoding...")
            self.knowledge_encoder = BertModel.from_pretrained('/root/autodl-tmp/CompDefect/bert-tiny')
            bert_hidden_size = self.knowledge_encoder.config.hidden_size
            
            # Knowledge投影器（用于分类任务 & 序列生成任务）
            # 128 (BERT-tiny) -> 768 (GraphCodeBERT)
            self.knowledge_projector = nn.Sequential(
                nn.Linear(bert_hidden_size, config.hidden_size),
                nn.Tanh()
            )
            
            # ❌ [DELETED] 删除 Stage 3A 的融合层，遵守“纯净通道”原则
            # self.knowledge_fusion_for_generation = ... (已删除)
            
            # BERT-tiny 专属 Tokenizer
            from transformers import BertTokenizer
            self.knowledge_tokenizer = BertTokenizer.from_pretrained('/root/autodl-tmp/CompDefect/bert-tiny')
        else:
            self.knowledge_tokenizer = None
        
        # ========== 冻结GraphCodeBERT前N层 ==========
        if freeze_encoder_layers > 0:
            logging.info(f"❄️  Freezing first {freeze_encoder_layers} layers of GraphCodeBERT...")
            for i in range(freeze_encoder_layers):
                for param in self.encoder.encoder.layer[i].parameters():
                    param.requires_grad = False
        
        self.classifier = ClassificationHead(config, use_knowledge=use_knowledge)
        self.config = config
        self.register_buffer("bias", torch.tril(torch.ones(2048, 2048)))
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.lsm = nn.LogSoftmax(dim=-1)
        self.sm = nn.Softmax(dim=-1)
        self.tie_weights()

        self.beam_size = beam_size
        self.max_length = max_length
        self.sos_id = sos_id
        self.eos_id = eos_id

    def _tie_or_clone_weights(self, first_module, second_module):
        if self.config.torchscript:
            first_module.weight = nn.Parameter(second_module.weight.clone())
        else:
            first_module.weight = second_module.weight

    def tie_weights(self):
        self._tie_or_clone_weights(self.lm_head, self.encoder.embeddings.word_embeddings)

    def encoder_inputs_embedding(self, source_ids, position_ids, attn_mask):
        nodes_mask = position_ids.eq(0)
        token_mask = position_ids.ge(2)
        inputs_embedding = self.encoder.embeddings.word_embeddings(source_ids)
        nodes_to_token_mask = nodes_mask[:, :, None] & token_mask[:, None, :] & attn_mask
        nodes_to_token_mask = nodes_to_token_mask / (nodes_to_token_mask.sum(-1) + 1e-10)[:, :, None]
        avg_embeddings = torch.einsum('abc, acd->abd', nodes_to_token_mask, inputs_embedding)
        inputs_embedding = inputs_embedding * (~nodes_mask)[:, :, None] + avg_embeddings * nodes_mask[:, :, None]
        return inputs_embedding

    def forward(self, bug_ids, bug_mask, bug_position_ids, bug_attn_mask,
                clean_ids, clean_mask, clean_position_ids, clean_attn_mask,
                knowledge_ids=None, knowledge_mask=None,
                fix_ids=None, fix_mask=None, labels=None, use_awl=False, no_inf=True, debug_mode=False,
                test_k_len=None):
        
        bs, l = bug_ids.size()

        # Input IDs 被为了 RAG 截断到了 447，但 Dataset 传来的 Mask 还是 512，必须裁掉多余部分
        if bug_attn_mask.size(1) > l:
            bug_attn_mask = bug_attn_mask[:, :l, :l]
        if clean_attn_mask.size(1) > l:
            clean_attn_mask = clean_attn_mask[:, :l, :l]
        # 👆👆👆 插入结束 👆👆👆

        # ========== 调试信息 (可选) ==========
        if not hasattr(self, '_debug_printed'):
            logging.info(f"🔍 DEBUG: bug_ids shape = {bug_ids.shape}")
            logging.info(f"🔍 DEBUG: bug_attn_mask cropped to = {bug_attn_mask.shape}") 
            # 应该显示 [bs, 447, 447]
            self._debug_printed = True
        
        # ========== 编码 Bug 和 Clean ==========
        inputs_ids = torch.cat((bug_ids.unsqueeze(1), clean_ids.unsqueeze(1)), 1).view(bs * 2, l)
        position_ids = torch.cat((bug_position_ids.unsqueeze(1), clean_position_ids.unsqueeze(1)), 1).view(bs * 2, l)
        attn_mask = torch.cat((bug_attn_mask.unsqueeze(1), clean_attn_mask.unsqueeze(1)), 1).view(bs * 2, l, l)

        inputs_embeddings = self.encoder_inputs_embedding(inputs_ids, position_ids, attn_mask)
        outputs = self.encoder(inputs_embeds=inputs_embeddings, attention_mask=attn_mask, position_ids=position_ids)[0]
        
        # ========== 编码 Knowledge (Sequence RAG) ==========
        knowledge_embedding_pool = None # 用于分类器 (Pooled)
        knowledge_seq_final = None      # 用于生成器 (Sequence)
        final_knowledge_mask = None     # 用于生成器Mask
        
        # ✅ [Item 4] 强制固定长度 64
        target_k_len = 64 

        if self.use_knowledge and knowledge_ids is not None:
            # 1. BERT-tiny 编码
            # knowledge_ids: [bs, raw_len]
            # knowledge_mask: [bs, raw_len] (1 for token, 0 for pad)
            
            # 验证有效性 (Skip logic abbreviated for clarity, keeping strictly essential)
            pad_id = self.knowledge_tokenizer.pad_token_id
            non_pad_ratio = (knowledge_ids != pad_id).float().mean().item()
            
            if non_pad_ratio > 0.01: # 只要有一点内容就处理
                k_outputs = self.knowledge_encoder(input_ids=knowledge_ids, attention_mask=knowledge_mask)
                raw_k_seq = k_outputs.last_hidden_state # [bs, raw_len, 128]
                
                # 2. 投影到 768 维
                proj_k_seq = self.knowledge_projector(raw_k_seq) # [bs, raw_len, 768]
                
                # 3. 计算 Pooled Embedding (用于分类) - 保持 Mean Pooling
                # Mask out padding before mean
                mask_expanded = knowledge_mask.unsqueeze(-1).expand(proj_k_seq.size()).float()
                sum_embeddings = torch.sum(proj_k_seq * mask_expanded, 1)
                sum_mask = torch.clamp(mask_expanded.sum(1), min=1e-9)
                knowledge_embedding_pool = sum_embeddings / sum_mask # [bs, 768]
                
                # 4. 🔥 [Item 3 & 5] 序列处理：Hard Truncation + Zero Padding
                # 我们需要构建 [bs, 64, 768] 的序列和 [bs, 64] 的 mask
                
                curr_len = proj_k_seq.size(1)
                
                if curr_len >= target_k_len:
                    # Case A: 截断 (Truncation)
                    knowledge_seq_final = proj_k_seq[:, :target_k_len, :]
                    final_knowledge_mask = knowledge_mask[:, :target_k_len] # [bs, 64]
                else:
                    # Case B: 补零 (Zero Padding)
                    padding_len = target_k_len - curr_len
                    
                    # Pad Embeddings with Zeros
                    zeros_emb = torch.zeros(bs, padding_len, 768, device=bug_ids.device)
                    knowledge_seq_final = torch.cat([proj_k_seq, zeros_emb], dim=1) # [bs, 64, 768]
                    
                    # Pad Mask with Zeros
                    zeros_mask = torch.zeros(bs, padding_len, device=bug_ids.device, dtype=knowledge_mask.dtype)
                    final_knowledge_mask = torch.cat([knowledge_mask, zeros_mask], dim=1) # [bs, 64]
                
            else:
                # 全是PAD的情况
                knowledge_embedding_pool = torch.zeros(bs, self.config.hidden_size, device=bug_ids.device)
                knowledge_seq_final = torch.zeros(bs, target_k_len, self.config.hidden_size, device=bug_ids.device)
                final_knowledge_mask = torch.zeros(bs, target_k_len, device=bug_ids.device, dtype=bug_mask.dtype)

        else:
            # use_knowledge=False
            if self.use_knowledge: # 如果开启了选项但没有ids (should not happen usually)
                 knowledge_embedding_pool = torch.zeros(bs, self.config.hidden_size, device=bug_ids.device)

        # ========== 分类器 ==========
        cls_logits, cls_embedding = self.classifier(outputs, knowledge_embedding_pool)
        cls_prob = self.sm(cls_logits)

        # ========== Generation Task ==========
        indices = [i for i in range(0, bs * 2, 2)]
        indices = torch.tensor(indices).cuda() if bug_ids.is_cuda else torch.tensor(indices)
        bug_outputs = outputs.index_select(0, indices)
        
        # 准备生成用的 Encoder Output
        outputs_for_generation = bug_outputs.clone()

        outputs_for_generation[:, 0, :] = cls_embedding  

        # 🔥 [Item 8] 纯净通道：不修改 Code Sequence，直接拼接 Knowledge
        if self.use_knowledge and knowledge_seq_final is not None:
            # Concat: [Code(512) ; Knowledge(64)] -> [bs, 576, 768]
            outputs_for_generation = torch.cat([
                outputs_for_generation, 
                knowledge_seq_final
            ], dim=1) 

        encoder_output = outputs_for_generation.permute([1, 0, 2]).contiguous() # [Seq, BS, Hidden]

        # ========== 构建最终 Mask (Double Masking) ==========
        # Base Mask: Code Mask (bug_mask)
        final_mask = bug_mask 

        if self.use_knowledge and final_knowledge_mask is not None:
            # 🔥 修正逻辑：不再判断 labels，不再判断 is_defect
            # 无论训练还是推理，无论分类器说是 Clean 还是 Bug
            # 始终将 Knowledge Mask 拼接到 Code Mask 后面
            # 让 Decoder 通过 Attention 权重自己去学 "Clean样本忽略知识"
            
            final_mask = torch.cat([bug_mask, final_knowledge_mask], dim=1) # [bs, 576]
            
            if debug_mode:
                # 这里的日志只打印一次，确认机制开启即可
                logging.info(f"🔍 Soft Attention Mode: Knowledge enabled for ALL samples.")

        # ========== Decoder ==========
        if fix_ids is not None:
            # Training
            attn_mask = -1e4 * (1 - self.bias[:fix_ids.shape[1], :fix_ids.shape[1]])
            tgt_embeddings = self.encoder.embeddings(fix_ids).permute([1, 0, 2]).contiguous()
            
            out = self.decoder(tgt_embeddings, encoder_output, tgt_mask=attn_mask,
                               memory_key_padding_mask=(1 - final_mask).bool()) # ✅ Correct Mask usage
            
            hidden_states = torch.tanh(self.dense(out)).permute([1, 0, 2]).contiguous()
            lm_logits = self.lm_head(hidden_states)
            
            # Loss Calculation (Standard)
            # ========== Loss Calculation (Modified for Clean Sample Masking) ==========
        # 1. 识别 Bug 样本：Clean 的 label 是 0，其他 1-16 是具体缺陷类型
            is_bug = (labels != 0).unsqueeze(1)  # 维度从 [bs] 扩展为 [bs, 1]，利用广播机制适配序列长度
        
        # 2. 生成双重掩码：既要是有效的非 PAD token，又必须属于 Bug 样本
            active_mask = fix_mask[..., 1:].ne(0) & is_bug
            active_loss = active_mask.reshape(-1)

            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = fix_ids[..., 1:].contiguous()

            loss_fct_gen = nn.CrossEntropyLoss(ignore_index=-1)
        
        # 3. 安全计算 gen_loss：增加 if 判断，防止某个 batch 里全是 Clean 样本导致无 token 可算而报错
            if active_loss.sum() > 0:
                gen_loss = loss_fct_gen(shift_logits.view(-1, shift_logits.size(-1))[active_loss],
                                    shift_labels.view(-1)[active_loss])
            else:
            # 如果全是 Clean 样本，生成 loss 强制为 0，且保留梯度计算图
                gen_loss = torch.tensor(0.0, device=cls_logits.device, requires_grad=True)

            loss_fct_cls = nn.CrossEntropyLoss()
            cls_loss = loss_fct_cls(cls_logits, labels)
            loss = cls_loss + gen_loss
            
            fake_awl = [torch.tensor(1.0), torch.tensor(1.0)]
            return loss, cls_loss, gen_loss, loss * active_loss.sum(), active_loss.sum(), fake_awl

        else:
            # Inference
            if no_inf:
                return cls_prob, None
            
            # Beam Search Setup
            preds = []
            device = bug_ids.device
            zero = torch.LongTensor(1).fill_(0).to(device)
            beams = [Beam(self.beam_size, self.sos_id, self.eos_id, device) for _ in range(bs)]
            
            context = encoder_output
            context_mask = final_mask # ✅ Correct Mask usage

            # Expand for beams
            context = torch.cat([context[:, i:i+1, :].repeat(1, self.beam_size, 1) for i in range(bs)], dim=1)
            context_mask = torch.cat([context_mask[i:i+1, :].repeat(self.beam_size, 1) for i in range(bs)], dim=0)
            
            input_ids = torch.cat([b.getCurrentState() for b in beams], dim=0).view(-1, 1)

            for step_idx in range(self.max_length):
                if all((b.done() for b in beams)): break
                
                attn_mask = -1e4 * (1 - self.bias[:input_ids.shape[1], :input_ids.shape[1]])
                tgt_embeddings = self.encoder.embeddings(input_ids).permute([1, 0, 2]).contiguous()
                
                out = self.decoder(tgt_embeddings, context, tgt_mask=attn_mask,
                                   memory_key_padding_mask=(1 - context_mask).bool())
                
                out = torch.tanh(self.dense(out))
                hidden_states = out.permute([1, 0, 2]).contiguous()[:, -1, :]
                out = self.lsm(self.lm_head(hidden_states)).data.view(bs, self.beam_size, -1)

                input_ids = input_ids.view(bs, self.beam_size, -1)
                input_ids_array = []
                for j, b in enumerate(beams):
                    b.advance(out[j, :])
                    input_ids[j].data.copy_(input_ids[j].data.index_select(0, b.getCurrentOrigin()))
                    input_ids_array.append(torch.cat((input_ids[j], b.getCurrentState()), -1))
                input_ids = torch.cat(input_ids_array, dim=0)
            
            for b in beams:
                hyp = b.getHyp(b.getFinal())
                pred = b.buildTargetTokens(hyp)[:self.beam_size]
                pred = [torch.cat([x.view(-1) for x in p] + [zero] * (self.max_length - len(p))).view(1, -1) for p in pred]
                preds.append(torch.cat(pred, 0).unsqueeze(0))

            preds = torch.cat(preds, 0)
            return cls_prob, preds


class Beam(object):
    def __init__(self, size, sos, eos, device=None):
        self.size = size
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = device
        self.scores = torch.FloatTensor(size).zero_().to(device)
        self.prevKs = []
        self.nextYs = [torch.LongTensor(size).fill_(0).to(device)]
        self.nextYs[0][0] = sos
        self._eos = eos
        self.eosTop = False
        self.finished = []

    def getCurrentState(self):
        if isinstance(self.nextYs[-1], torch.Tensor):
            batch = self.nextYs[-1].clone().detach().to(device=self.device, dtype=torch.long).view(-1, 1)
        else:
            batch = torch.tensor(self.nextYs[-1], device=self.device, dtype=torch.long).view(-1, 1)
        return batch

    def getCurrentOrigin(self):
        return self.prevKs[-1]

    def advance(self, wordLk):
        numWords = wordLk.size(1)

        if len(self.prevKs) > 0:
            beamLk = wordLk + self.scores.unsqueeze(1).expand_as(wordLk)

            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] == self._eos:
                    beamLk[i] = -1e20
        else:
            beamLk = wordLk[0]
        flatBeamLk = beamLk.view(-1)
        bestScores, bestScoresId = flatBeamLk.topk(self.size, 0, True, True)

        self.scores = bestScores

        prevK = bestScoresId // numWords
        self.prevKs.append(prevK)
        self.nextYs.append((bestScoresId - prevK * numWords))

        for i in range(self.nextYs[-1].size(0)):
            if self.nextYs[-1][i] == self._eos:
                s = self.scores[i]
                self.finished.append((s, len(self.nextYs) - 1, i))

        if self.nextYs[-1][0] == self._eos:
            self.eosTop = True

    def done(self):
        return self.eosTop and len(self.finished) >= self.size

    def getFinal(self):
        if len(self.finished) == 0:
            self.finished.append((self.scores[0], len(self.nextYs) - 1, 0))
        self.finished.sort(key=lambda a: -a[0])
        if len(self.finished) != self.size:
            unfinished = []
            for i in range(self.nextYs[-1].size(0)):
                if self.nextYs[-1][i] != self._eos:
                    s = self.scores[i]
                    unfinished.append((s, len(self.nextYs) - 1, i))
            unfinished.sort(key=lambda a: -a[0])
            self.finished += unfinished[:self.size - len(self.finished)]
        return self.finished[:self.size]

    def getHyp(self, beam_res):
        hyps = []
        for _, timestep, k in beam_res:
            hyp = []
            for j in range(len(self.prevKs[:timestep]) - 1, -1, -1):
                hyp.append(self.nextYs[j + 1][k])
                k = self.prevKs[j][k]
            hyps.append(hyp[::-1])
        return hyps

    def buildTargetTokens(self, preds):
        sentence = []
        for pred in preds:
            tokens = []
            for tok in pred:
                if tok == self._eos:
                    break
                tokens.append(tok)
            sentence.append(tokens)
        return sentence