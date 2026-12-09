import os
from typing import Union, List
from pkg_resources import packaging
import torch
import numpy as np
from lib.simple_tokenizer import SimpleTokenizer as _Tokenizer
# from open_clip import tokenizer
# simple_tokenizer = tokenizer.SimpleTokenizer()
from copy import deepcopy
import torch.nn as nn
import  torch.nn.functional as F

_tokenizer = _Tokenizer()

def tokenize(texts: Union[str, List[str]], context_length: int = 77, truncate: bool = False) -> Union[torch.IntTensor, torch.LongTensor]:

    if isinstance(texts, str):
        texts = [texts]

    sot_token = _tokenizer.encoder["<|startoftext|>"]
    eot_token = _tokenizer.encoder["<|endoftext|>"]
    all_tokens = [[sot_token] + _tokenizer.encode(text) + [eot_token] for text in texts]
    if packaging.version.parse(torch.__version__) < packaging.version.parse("1.8.0"):
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.long)
    else:
        result = torch.zeros(len(all_tokens), context_length, dtype=torch.int)

    for i, tokens in enumerate(all_tokens):
        if len(tokens) > context_length:
            if truncate:
                tokens = tokens[:context_length]
                tokens[-1] = eot_token
            else:
                raise RuntimeError(f"Input {texts[i]} is too long for context length {context_length}")
        result[i, :len(tokens)] = torch.tensor(tokens)

    return result

def _get_clones(module, N):
    return nn.ModuleList([deepcopy(module) for i in range(N)])

class CLIP_PromptLearner(nn.Module):
    def __init__(self, clip_model, design_details):
        super().__init__()
        classnames = ["object"]
        self.n_cls = len(classnames)
        self.n_ctx = design_details["Prompt_length"]
        n_ctx_pos = self.n_ctx
        n_ctx_neg = self.n_ctx
        self.text_encoder_n_ctx = design_details["learnabel_text_embedding_length"]
        ctx_init_pos = ""
        ctx_init_neg = ""
        dtype = clip_model.transformer.get_cast_dtype()
        ctx_dim = clip_model.ln_final.weight.shape[0]
        self.classnames = classnames

        self.state_normal_list = [
            "good {}",
        ]

        self.state_anomaly_list = [
            "damaged {}",
        ]

        normal_num = len(self.state_normal_list)
        anormaly_num = len(self.state_anomaly_list)
        self.normal_num = normal_num
        self.anormaly_num = anormaly_num

        if ctx_init_pos and ctx_init_neg:
            # use given words to initialize context vectors
            ctx_init_pos = ctx_init_pos.replace("_", " ")
            ctx_init_neg = ctx_init_neg.replace("_", " ")
            n_ctx_pos = len(ctx_init_pos.split(" "))
            n_ctx_neg = len(ctx_init_neg.split(" "))
            #初始化text成bpd编码
            prompt_pos = tokenize(ctx_init_pos)
            prompt_neg = tokenize(ctx_init_neg)
            with torch.no_grad():
                #生成相应的text embedding
                embedding_pos = clip_model.token_embedding(prompt_pos).type(dtype)
                embedding_neg = clip_model.token_embedding(prompt_neg).type(dtype)
            #这些是去除出来EOS 和 # CLS, EOS， 获得可学习的textual prompt
            ctx_vectors_pos = embedding_pos[0, 1: 1 + n_ctx_pos, :]
            ctx_vectors_neg = embedding_neg[0, 1: 1 + n_ctx_neg, :]
            prompt_prefix_pos = ctx_init_pos
            prompt_prefix_neg = ctx_init_neg
            if True:
                ctx_vectors_pos_ = []
                ctx_vectors_neg_ = []
                for _ in range(self.n_cls):
                    ctx_vectors_pos_.append(deepcopy(ctx_vectors_pos))
                    ctx_vectors_neg_.append(deepcopy(ctx_vectors_neg))
                ctx_vectors_pos = torch.stack(ctx_vectors_pos_, dim=0)
                ctx_vectors_neg = torch.stack(ctx_vectors_neg_, dim=0)

        else:
            # Random Initialization
            if True:
                #print("Initializing class-specific contexts")
                #这里是cls是类的个数，n_ctx_pos代表learnable token的长度，ctx_dim表示prompt的dimension
                ctx_vectors_pos = torch.empty(self.n_cls, self.normal_num, n_ctx_pos, ctx_dim, dtype=dtype) #[1,1,12,768]
                ctx_vectors_neg = torch.empty(self.n_cls, self.anormaly_num, n_ctx_neg, ctx_dim, dtype=dtype) #[1,1,12,768]
            else:
                #print("Initializing a generic context")
                ctx_vectors_pos = torch.empty(n_ctx_pos, ctx_dim, dtype=dtype)
                ctx_vectors_neg = torch.empty(n_ctx_neg, ctx_dim, dtype=dtype)
            nn.init.normal_(ctx_vectors_pos, std=0.02)
            nn.init.normal_(ctx_vectors_neg, std=0.02)
            prompt_prefix_pos = " ".join(["X"] * n_ctx_pos) #
            prompt_prefix_neg = " ".join(["X"] * n_ctx_neg) #
        self.compound_prompts_depth = design_details["learnabel_text_embedding_depth"]
        self.compound_prompts_text = nn.ParameterList([nn.Parameter(torch.empty(self.text_encoder_n_ctx, ctx_dim))
                                                      for _ in range(self.compound_prompts_depth - 1)])# [4,768]parameterlist:8
        for single_para in self.compound_prompts_text:
            #print("single_para", single_para.shape)
            nn.init.normal_(single_para, std=0.02)

        single_layer = nn.Linear(ctx_dim, 896)
        self.compound_prompt_projections = _get_clones(single_layer, self.compound_prompts_depth - 1)


        self.ctx_pos = nn.Parameter(ctx_vectors_pos)  # 12
        self.ctx_neg = nn.Parameter(ctx_vectors_neg)  # 12

        classnames = [name.replace("_", " ") for name in classnames]
        name_lens = [len(_tokenizer.encode(name)) for name in classnames]

        prompts_pos = [prompt_prefix_pos +  " " + template.format(name)+ "." for template in self.state_normal_list for name in classnames]
        prompts_neg = [prompt_prefix_neg +  " " + template.format(name)+ "." for template in self.state_anomaly_list for name in classnames]

        tokenized_prompts_pos = []
        tokenized_prompts_neg = []

        for p_pos in prompts_pos:
            tokenized_prompts_pos.append(tokenize(p_pos))#[1,77]
        for p_neg in prompts_neg:
            tokenized_prompts_neg.append(tokenize(p_neg))#[1,77]
        tokenized_prompts_pos = torch.cat(tokenized_prompts_pos)#
        tokenized_prompts_neg = torch.cat(tokenized_prompts_neg)#
        #生成相应的text embedding
        with torch.no_grad():
            embedding_pos = clip_model.token_embedding(tokenized_prompts_pos).type(dtype) #[1,77,768]
            embedding_neg = clip_model.token_embedding(tokenized_prompts_neg).type(dtype) #[1,77,768]
            n, l, d = embedding_pos.shape
            #print("embedding_pos", embedding_pos.shape)
            embedding_pos = embedding_pos.reshape(normal_num, self.n_cls, l, d).permute(1, 0, 2, 3) #[1,1,77,768]
            embedding_neg = embedding_neg.reshape(anormaly_num, self.n_cls, l, d).permute(1, 0, 2, 3)#[1,1,77,768]


        self.register_buffer("token_prefix_pos", embedding_pos[:, :, :1, :] ) #[1,1,1,768]
        self.register_buffer("token_suffix_pos", embedding_pos[:, :,1 + n_ctx_pos:, :]) #[1,1,64,768]
        self.register_buffer("token_prefix_neg", embedding_neg[:,:, :1, :])#[1,1,1,768]
        self.register_buffer("token_suffix_neg", embedding_neg[:, :, 1 + n_ctx_neg:, :])#[1,1,64,768]

        n, d = tokenized_prompts_pos.shape #1,77
        tokenized_prompts_pos = tokenized_prompts_pos.reshape(normal_num, self.n_cls, d).permute(1, 0, 2)# [1,1,77]

        n, d = tokenized_prompts_neg.shape #1,77
        tokenized_prompts_neg = tokenized_prompts_neg.reshape(anormaly_num, self.n_cls, d).permute(1, 0, 2)# [1,1,77]

        self.n_ctx_pos = n_ctx_pos #64
        self.n_ctx_neg = n_ctx_neg #64
        # tokenized_prompts = torch.cat([tokenized_prompts_pos, tokenized_prompts_neg], dim=0)  # torch.Tensor
        self.register_buffer("tokenized_prompts_pos", tokenized_prompts_pos) #
        self.register_buffer("tokenized_prompts_neg", tokenized_prompts_neg) #
        # print("tokenized_prompts shape", self.tokenized_prompts_pos.shape, self.tokenized_prompts_neg.shape)

        self.att_mlp = nn.Sequential(
            nn.Linear(ctx_dim * 2, ctx_dim),
            nn.Tanh(),
            nn.Linear(ctx_dim, 1)
        )

        self.ctx_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, cls_id=None, normal_text=None, abnormal_text=None):

        prefix_pos = self.token_prefix_pos #[1,1,1,768]
        prefix_neg = self.token_prefix_neg #[1,1,1,768]
        ctx_pos = self.ctx_pos #[1,1,12,768]
        ctx_neg = self.ctx_neg #[1,1,12,768]
        suffix_pos = self.token_suffix_pos #[1,1,64,768]
        suffix_neg = self.token_suffix_neg #[1,1,64,768]
        max_len = 77
        ##########################################
        if normal_text is not None:
            sp = normal_text
            B, P, D = sp.shape
            v = ctx_pos[0, 0] #[12,768]
            M = v.shape[0] #12
            sp_exp = sp.unsqueeze(2).expand(B, P, M, D)
            v_exp = v.unsqueeze(0).unsqueeze(0).expand(B, P, M, D)
            att_input = torch.cat([sp_exp, v_exp], dim=-1)
            score = self.att_mlp(att_input).squeeze(-1)
            att = torch.softmax(score, dim=-1)
            c_p = torch.sum(att.unsqueeze(-1) * v_exp, dim=2)
            c_total = c_p.sum(dim=1)
            ctx_pos = ctx_pos + self.ctx_scale * c_total.mean(dim=0).view(1, 1, 1, D)
            ################################################

        if abnormal_text is not None:
            sp = abnormal_text
            B, P, D = sp.shape
            v = ctx_neg[0, 0]
            M = v.shape[0]
            sp_exp = sp.unsqueeze(2).expand(B, P, M, D)
            v_exp = v.unsqueeze(0).unsqueeze(0).expand(B, P, M, D)
            att_input = torch.cat([sp_exp, v_exp], dim=-1)
            score = self.att_mlp(att_input).squeeze(-1)
            att = torch.softmax(score, dim=-1)
            c_p = torch.sum(att.unsqueeze(-1) * v_exp, dim=2)
            c_total = c_p.sum(dim=1)
            ctx_neg = ctx_neg + self.ctx_scale * c_total.mean(dim=0).view(1, 1, 1, D)
        ####################################################
        prompts_pos = torch.cat(
            [
                prefix_pos,  # (n_cls, 1, dim)
                ctx_pos,  # (n_cls, n_ctx, dim)
                suffix_pos,  # (n_cls, *, dim)
            ],
            dim=2,
        )

        prompts_neg = torch.cat(
            [
                prefix_neg,  # (n_cls, 1, dim)
                ctx_neg,  # (n_cls, n_ctx, dim)
                suffix_neg,  # (n_cls, *, dim)
            ],
            dim=2,
        )

        _, _, l, d = prompts_pos.shape
        prompts_pos = prompts_pos.reshape(-1, l, d)
        _, _, l, d = prompts_neg.shape
        prompts_neg = prompts_neg.reshape(-1, l, d)
        prompts = torch.cat([prompts_pos, prompts_neg], dim=0)

        _, l, d = self.tokenized_prompts_pos.shape
        tokenized_prompts_pos = self.tokenized_prompts_pos.reshape(-1,  d)
        _, l, d = self.tokenized_prompts_neg.shape
        tokenized_prompts_neg = self.tokenized_prompts_neg.reshape(-1,  d)
        tokenized_prompts = torch.cat((tokenized_prompts_pos, tokenized_prompts_neg), dim = 0)

        return prompts, tokenized_prompts, self.compound_prompts_text
