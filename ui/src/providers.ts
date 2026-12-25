const names: Record<string, string> = {
  desearch: "Desearch",
  exa: "Exa",
  parallel: "Parallel",
  tavily: "Tavily",
  you: "You.com",
  linkup: "Linkup",
  tinyfish: "TinyFish",
  deepseek: "DeepSeek",
  brave: "Brave",
  openai: "OpenAI",
};

export const providerName = (id: string) => names[id] ?? id;
