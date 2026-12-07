"""KLmin: definition pending (kept as a placeholder)."""


def klmin(model, ref, l, w, args):
    raise NotImplementedError(
        "KLmin 定义待定：KL 在文献中是 retain 正则项（GA+KL），方向/CE-vs-KL 与现行实现不一致。"
        "需读完原论文（Yao et al. 2024 ACL；arXiv:2410.08109 Eq.5）后再落实，"
        "并决定它是 'GA + 统一 λ·KL(ref‖θ)' 的别名还是带自有正则的独立方法。"
    )
