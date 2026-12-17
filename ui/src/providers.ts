const names: Record<string, string> = {
  desearch: "Desearch",
  exa: "Exa",
  parallel: "Parallel",
  tavily: "Tavily",
};

export const providerName = (id: string) => names[id] ?? id;
