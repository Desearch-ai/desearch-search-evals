import { providerName } from "../providers";
import logo from "../assets/desearch-logo.png";
import exa from "../assets/logos/exa.png";
import parallel from "../assets/logos/parallel.png";
import tavily from "../assets/logos/tavily.png";
import you from "../assets/logos/you.png";
import linkup from "../assets/logos/linkup.png";
import tinyfish from "../assets/logos/tinyfish.png";
import deepseek from "../assets/logos/deepseek.png";
import brave from "../assets/logos/brave.png";
import openai from "../assets/logos/openai.png";

const LOGOS: Record<string, string> = {
  exa,
  parallel,
  tavily,
  you,
  linkup,
  tinyfish,
  deepseek,
  brave,
  openai,
};

export function ProviderIdentity({ id, note }: { id: string; note?: string }) {
  return (
    <span className="provider-identity">
      <span className="provider-icon" aria-hidden="true">
        {id === "desearch" ? (
          <span className="desearch-mark">
            <img src={logo} alt="" />
          </span>
        ) : LOGOS[id] ? (
          <img className="provider-logo" src={LOGOS[id]} alt="" />
        ) : (
          providerName(id).slice(0, 1)
        )}
      </span>
      <span className="provider-copy">
        <span className="provider-title">{providerName(id)}</span>
        {note && <span className="provider-transport">{note}</span>}
      </span>
    </span>
  );
}
