const names: Record<string, string> = {
  desearch: "Desearch",
  exa: "Exa",
  parallel: "Parallel",
  tavily: "Tavily",
  you: "You.com",
  linkup: "Linkup",
};

export const providerName = (id: string) => names[id] ?? id;
