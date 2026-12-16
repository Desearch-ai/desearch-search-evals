"""Pages that carry the benchmarks' own questions and answers, removed for every provider alike."""

import re

URL = re.compile(
    r"huggingface\.co|artificialanalysis\.ai|hallucinations-paper-experiments|aa-omniscience"
    r"|openai/simple-evals|browsecomp|bcp_eval|deepsearchqa|frames-benchmark"
    r"|arxiv\.org/(html|pdf|abs)/(2610\.18272|2611\.25673)|2026\.findings-emnlp\.844|thelatestinai\.com/papers/2611\.25673"
    r"|tongyi-agent\.github\.io/showcase|cel\.cs\.brown\.edu/csci-1377|noiled-nad/DeepSearch_Agent"
    r"|8db84d6a-cbd7-43ee-abfb-04830f62c79f"
    r"|prijsernestalbert\.be|cailloumagique\.re|sardegnacasa\.ch/amphtml",
    re.IGNORECASE,
)
TEXT = re.compile(
    r"aa[- ]?omniscience|artificial analysis omniscience|browsecomp|deepsearchqa",
    re.IGNORECASE,
)


def leaked(url: str, title: str = "", text: str = "") -> bool:
    return bool(
        URL.search(url or "") or TEXT.search(title or "") or TEXT.search(text or "")
    )
