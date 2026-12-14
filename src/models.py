"""TextCNN、中文 BERT 分类器和门控注意力池化。"""

import torch
from torch import nn

from clean import LABELS


# ---------------------------------------------------------------- 1. TextCNN
class TextCNN(nn.Module):
    def __init__(self, vocab_size, pad_id, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 128, padding_idx=pad_id)
        self.convs = nn.ModuleList(nn.Conv1d(128, 128, size) for size in (2, 3, 4))
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(128 * len(self.convs), len(LABELS))

    def forward(self, inputs, mask):
        embedded = self.embedding(inputs).transpose(1, 2)
        pooled = []
        for conv in self.convs:
            width = conv.kernel_size[0]
            valid_windows = mask.unfold(1, width, 1).all(dim=-1)
            features = conv(embedded).relu()
            pooled.append(features.masked_fill(~valid_windows.unsqueeze(1), 0).amax(dim=-1))
        return self.classifier(self.dropout(torch.cat(pooled, dim=1)))


# ---------------------------------------------------------------- 2. BERT 主干与注意力
class BertClassifier(nn.Module):
    def __init__(self, backbone, dropout, attention):
        super().__init__()
        self.backbone = backbone
        hidden_size = backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, len(LABELS))
        self.attention_score = nn.Linear(hidden_size, 1, bias=False) if attention else None
        if attention:
            self.alpha = nn.Parameter(torch.zeros(()))

    def pool_attention(self, states, mask):
        scores = self.attention_score(states).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = scores.float().softmax(dim=-1).to(states.dtype)
        pooled = (weights.unsqueeze(-1) * states).sum(dim=1)
        return pooled, weights

    def forward(self, inputs, mask):
        output = self.backbone(input_ids=inputs, attention_mask=mask.to(torch.long), return_dict=True)
        pooled = output.pooler_output
        if self.attention_score is not None:
            attended, _ = self.pool_attention(output.last_hidden_state, mask)
            pooled = pooled + self.alpha * (attended - pooled)
        return self.classifier(self.dropout(pooled))


def build_model(spec, use_pretrained=False):
    """训练首次可读取预训练权重，加载实验 checkpoint 时直接按本地配置构建。"""
    family = spec["family"]
    if family == "textcnn":
        return TextCNN(spec["vocab_size"], spec["pad_id"], spec["dropout"])
    if family != "bert":
        raise ValueError(f"未知模型类型：{family}")

    from transformers import BertConfig, BertModel

    if use_pretrained:
        backbone = BertModel.from_pretrained(spec["model_name"], revision=spec.get("model_revision"))
        spec["bert_config"] = backbone.config.to_dict()
        spec["resolved_revision"] = getattr(backbone.config, "_commit_hash", None)
        spec["attention_backend"] = backbone.config._attn_implementation
    else:
        config = BertConfig.from_dict(spec["bert_config"])
        config._attn_implementation = spec.get("attention_backend")
        backbone = BertModel(config)
    return BertClassifier(backbone, spec["dropout"], spec["attention"])


def load_shared_weights(model, state):
    """E3 只额外初始化注意力打分和门控，其余权重从 E2 复制。"""
    missing, unexpected = model.load_state_dict(state, strict=False)
    if set(missing) != {"alpha", "attention_score.weight"} or unexpected:
        raise ValueError(f"E2/E3 初始权重无法对齐，缺少 {missing}，多出 {unexpected}")
