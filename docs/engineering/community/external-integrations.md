# External integrations: playbook and ledger

Between 2026-11-11 and 2026-12-31 we opened nearly 300 pull requests and a few
issues in other open-source projects so that they work with Rapid-MLX. 96 were
merged. This page keeps what we learned and lists what landed, distilled
from the scratch notes kept on the operator's machine.

## What gets merged

Bug fixes that a maintainer can reproduce merged most often and fastest, often
within a day. A new named preset or list row merged far less often when the
app already had a generic OpenAI-compatible option. Several maintainers
declined preset-only changes, or added Rapid-MLX themselves after an issue.

These bugs came up again and again in apps that talk to a local
OpenAI-compatible server. Each makes a good, small pull request:

| Bug | What the user sees | Typical fix |
| --- | --- | --- |
| API key required for a keyless local server | "Missing credentials", a disabled Save button, or an empty model list | Send a placeholder key only when a custom base URL is set and no key is configured; keep hosted providers strict |
| Base URL joined twice | `/v1/v1/models` or `//chat/completions`, then 404 | Strip trailing slashes; drop a duplicated `/v1` |
| Context window ignored | The app assumes a default window (32k to 272k), compacts too late, or the server rejects long prompts | Read `max_model_len`, then `context_window`, then `context_length` from `/v1/models` |
| Server type guessed from the port | A Rapid-MLX server on port 8000 shows up as vLLM | Read `owned_by` from `/v1/models`; Rapid-MLX reports `rapid-mlx` |

What Rapid-MLX exposes for these checks is documented for app developers in
the [AI clients guide](../../guides/ai-clients.md#for-app-developers).

## Choosing a target

- The repository is active (pushed in the last 30 days) and has merged pull
  requests from outside contributors recently. Owner-only or team-only merge
  histories rarely accept outside changes.
- The app already lets users point at Ollama, LM Studio, llama.cpp, vLLM or a
  generic OpenAI-compatible endpoint, so the change is small and shaped like
  existing code.
- Search for existing pull requests and issues about Rapid-MLX before starting.
  Do not reopen a change a maintainer closed unless they asked for it.

## Before opening

- Read CONTRIBUTING, the pull-request template, and any AI-contribution policy.
  A CLA, DCO sign-off, relicensing grant or "I reviewed every line" attestation
  is a decision for the account owner, never for an agent.
- If the project asks for an issue first, open a short issue instead.
- Mirror the lightest existing pattern. Keep the diff small, with a regression
  test that fails before the fix.
- Verify against a real server: `rapid-mlx serve qwen3.5-4b-4bit --port 8000`,
  then exercise the app's own code path, not only `curl`. Record before and
  after results in the pull-request body.
- Where the project promises local or private operation, document
  `rapid-mlx --no-telemetry serve <model> --port 8000`. Do not claim that
  Rapid-MLX makes no network calls.
- Pin `--port`, say that `pip install rapid-mlx` needs Python 3.12+, and
  run the server in its own terminal in setup instructions.
- For containers or remote clients, document `--trusted-hosts`; otherwise the
  server answers 400 "Invalid host header".
- Do not name other projects as the inspiration for a change.

## After opening

- Answer maintainer and bot review comments by fixing the code, pushing, and
  replying briefly. Do not ping maintainers or bump threads.
- Resolve merge conflicts on our branch promptly; some projects close
  conflicted pull requests automatically.
- Accept "no" gracefully. When a maintainer prefers a vendor-neutral example
  or asks for a reproducible gap first, close the pull request instead of
  arguing.
- Some projects auto-close old pull requests with few reactions. Do not ask
  to reopen them.

## Pitfalls for agents doing this work

- Several agents sharing one machine: check that a port is free before
  starting a test server, never stop processes you did not start, and never
  use a bare `git stash` in a shared checkout.
- Keep scratch clones outside the repository and delete them once the branch
  is pushed; package caches from a few days of work reached 18 GB.
- GitHub's search API rate limit is shared across agents; pace searches.

## Merged pull requests

The 96 changes below were merged by the projects' maintainers. Projects that
added Rapid-MLX on their own after an issue are not listed.

| Merged | Project | Change |
| --- | --- | --- |
| 2026-11-12 | [andrew-waters/orchard#178](https://github.com/andrew-waters/orchard/pull/178) | Detect Rapid-MLX model servers in the AI Models section |
| 2026-11-12 | [devoxx/DevoxxGenieIDEAPlugin#1404](https://github.com/devoxx/DevoxxGenieIDEAPlugin/pull/1404) | feat(llm): add Rapid-MLX as local LLM provider |
| 2026-11-13 | [huggingface/hub-docs#3000](https://github.com/huggingface/hub-docs/pull/3000) | Add Rapid-MLX to Hub local cache applications |
| 2026-11-16 | [NousResearch/hermes-agent#155522](https://github.com/NousResearch/hermes-agent/pull/155522) | feat(plugins): catalog managed Rapid-MLX runtime |
| 2026-11-20 | [webbrain-one/webbrain#3386](https://github.com/webbrain-one/webbrain/pull/3386) | Add Rapid-MLX local inference provider |
| 2026-11-21 | [MODSetter/SurfSense#2444](https://github.com/MODSetter/SurfSense/pull/2444) | docs(www): add Rapid-MLX local server guide |
| 2026-11-21 | [thushan/olla#271](https://github.com/thushan/olla/pull/271) | feat: backend rapid-mlx |
| 2026-11-22 | [assafelovic/gpt-researcher#2340](https://github.com/assafelovic/gpt-researcher/pull/2340) | docs: document Rapid-MLX for local chat and embeddings |
| 2026-11-26 | [thedotmack/claude-mem#6502](https://github.com/thedotmack/claude-mem/pull/6502) | feat: add Rapid-MLX preset for the openai-compatible provider |
| 2026-11-27 | [ThinkInAIXYZ/deepchat#2578](https://github.com/ThinkInAIXYZ/deepchat/pull/2578) | feat(provider): add Rapid-MLX |
| 2026-11-29 | [SubtitleEdit/subtitleedit#17289](https://github.com/SubtitleEdit/subtitleedit/pull/17289) | docs: mention Rapid-MLX for the OpenAI Compatible API translate engine |
| 2026-11-30 | [milind-soni/OpenMausBot#7360](https://github.com/milind-soni/OpenMausBot/pull/7360) | feat(local-inject): discover Rapid-MLX on this Mac |
| 2026-12-01 | [rowboatlabs/rowboat#1415](https://github.com/rowboatlabs/rowboat/pull/1415) | docs: add Rapid-MLX local model setup |
| 2026-12-02 | [aandrew-me/tgpt#555](https://github.com/aandrew-me/tgpt/pull/555) | Add Rapid-MLX provider |
| 2026-12-02 | [cosmicstack-labs/mercury-agent#329](https://github.com/cosmicstack-labs/mercury-agent/pull/329) | feat(providers): add Rapid-MLX local provider |
| 2026-12-02 | [xlite-dev/Awesome-LLM-Inference#220](https://github.com/xlite-dev/Awesome-LLM-Inference/pull/220) | Add Rapid-MLX to CPU/Single GPU/FPGA/NPU/Mobile Inference |
| 2026-12-03 | [StarTrail-org/LEANN#502](https://github.com/StarTrail-org/LEANN/pull/502) | docs: add Rapid-MLX to local OpenAI-compatible endpoints |
| 2026-12-03 | [billmei/every-chatgpt-gui#116](https://github.com/billmei/every-chatgpt-gui/pull/116) | Add Rapid-MLX Desktop to Open Source > Desktop |
| 2026-12-03 | [tangency-labs/solidcraft#25842](https://github.com/tangency-labs/solidcraft/pull/25842) | Assistant: a Rapid-MLX preset for local models on Apple Silicon Macs |
| 2026-12-06 | [codewhale-hq/Codewhale#7655](https://github.com/codewhale-hq/Codewhale/pull/7655) | docs(providers): add Rapid-MLX as a local OpenAI-compatible route |
| 2026-12-09 | [54yyyu/zotero-mcp#879](https://github.com/54yyyu/zotero-mcp/pull/879) | docs(semantic): add Rapid-MLX local embeddings and re-ranking setup |
| 2026-12-09 | [ethereum-lists/chains#9202](https://github.com/ethereum-lists/chains/pull/9202) | Add IoTeX BunkerNet (chainId 4691, incubating) |
| 2026-12-09 | [stenolabs/stenoai#635](https://github.com/stenolabs/stenoai/pull/635) | docs: add a Rapid-MLX page for running Steno's model locally on Apple Silicon |
| 2026-12-10 | [Mirascope/mirascope#3048](https://github.com/Mirascope/mirascope/pull/3048) | fix(python): preserve slashes in scoped OpenAI model names |
| 2026-12-10 | [ShenSeanChen/waku-agent#429](https://github.com/ShenSeanChen/waku-agent/pull/429) | Name Rapid-MLX as a local server in getting started |
| 2026-12-10 | [langbot-app/LangBot#3279](https://github.com/langbot-app/LangBot/pull/3279) | feat(provider): add Rapid-MLX local LLM requester manifest |
| 2026-12-10 | [zeroclaw-labs/zeroclaw#12827](https://github.com/zeroclaw-labs/zeroclaw/pull/12827) | docs(providers): add a Rapid-MLX example for the custom slot |
| 2026-12-11 | [danielmiessler/Fabric#2361](https://github.com/danielmiessler/Fabric/pull/2361) | feat(providers): add Rapid-MLX as an OpenAI-compatible provider |
| 2026-12-11 | [tickernelz/opencode-mem#553](https://github.com/tickernelz/opencode-mem/pull/553) | fix(ai): allow key-less openai-chat for loopback servers |
| 2026-12-14 | [CaviraOSS/PageLM#163](https://github.com/CaviraOSS/PageLM/pull/163) | feat: add Rapid-MLX as a local AI provider |
| 2026-12-14 | [siddsachar/row-bot#1412](https://github.com/siddsachar/row-bot/pull/1412) | feat(providers): add a Rapid-MLX endpoint profile on macOS |
| 2026-12-14 | [zylon-ai/private-gpt#2505](https://github.com/zylon-ai/private-gpt/pull/2505) | docs: add Rapid-MLX provider guide |
| 2026-12-16 | [lfnovo/open-notebook#1668](https://github.com/lfnovo/open-notebook/pull/1668) | docs: add Rapid-MLX to the OpenAI-compatible provider guide |
| 2026-12-16 | [saadkamal/opensky#152](https://github.com/saadkamal/opensky/pull/152) | docs: add Rapid-MLX as a local route on Apple silicon |
| 2026-12-18 | [AlexsJones/llmfit#1427](https://github.com/AlexsJones/llmfit/pull/1427) | feat(providers): detect Rapid-MLX as an MLX runtime |
| 2026-12-18 | [SillyTavern/SillyTavern-Docs#233](https://github.com/SillyTavern/SillyTavern-Docs/pull/233) | Add Rapid-MLX to custom endpoint compatible backends |
| 2026-12-18 | [cosZone/MoePeek#143](https://github.com/cosZone/MoePeek/pull/143) | feat: add Rapid-MLX as a local LLM provider |
| 2026-12-18 | [tingly-dev/tingly-box#3196](https://github.com/tingly-dev/tingly-box/pull/3196) | feat(catalog): add Rapid-MLX self-hosted preset |
| 2026-12-19 | [leemysw/yovoice#283](https://github.com/leemysw/yovoice/pull/283) | feat(ai): add Rapid-MLX local service preset |
| 2026-12-20 | [DIYgod/pinky#375](https://github.com/DIYgod/pinky/pull/375) | feat(pilot): add Rapid-MLX to Ask Pinky's model services |
| 2026-12-20 | [SaarthurR/atticus-mac#44](https://github.com/SaarthurR/atticus-mac/pull/44) | Offer a Rapid-MLX server on port 8000 as Use Rapid-MLX instead of Use vLLM |
| 2026-12-20 | [SlimeBoyOwO/LingChat#992](https://github.com/SlimeBoyOwO/LingChat/pull/992) | feat: 新增 Rapid-MLX 本地推理预设 |
| 2026-12-20 | [openfilm/openfilm#744](https://github.com/openfilm/openfilm/pull/744) | Desktop: name a Rapid-MLX server on this computer and read which of its models see pictures |
| 2026-12-21 | [rockbenben/subtitle-translator#103](https://github.com/rockbenben/subtitle-translator/pull/103) | feat(translation): add Rapid-MLX local runtime endpoint preset |
| 2026-12-22 | [Razee4315/Paperling#334](https://github.com/Razee4315/Paperling/pull/334) | feat(ai): add a Rapid-MLX local preset |
| 2026-12-22 | [dathere/qsv#5235](https://github.com/dathere/qsv/pull/5235) | docs(describegpt): list Rapid-MLX as a tested local LLM |
| 2026-12-22 | [nejib1/Free-LLM#83](https://github.com/nejib1/Free-LLM/pull/83) | Add Rapid-MLX to local tools |
| 2026-12-22 | [neuml/txtai#2004](https://github.com/neuml/txtai/pull/2004) | Add Rapid-MLX to OpenAI client LLM examples |
| 2026-12-22 | [onmyway133/awesome-machine-learning#13](https://github.com/onmyway133/awesome-machine-learning/pull/13) | Add Rapid-MLX to Metal |
| 2026-12-22 | [qownnotes/scripts#311](https://github.com/qownnotes/scripts/pull/311) | Add Rapid-MLX AI backend integration |
| 2026-12-22 | [veloxbase/veloxdb#78](https://github.com/veloxbase/veloxdb/pull/78) | feat(veloxy): add Rapid-MLX as a local AI provider |
| 2026-12-23 | [SeraphimSerapis/tool-eval-bench#410](https://github.com/SeraphimSerapis/tool-eval-bench/pull/410) | feat: add Rapid-MLX backend identification |
| 2026-12-23 | [atomantic/PortOS#25705](https://github.com/atomantic/PortOS/pull/25705) | feat(runtimes): add Rapid-MLX as an operator-started local runtime on :8005 |
| 2026-12-23 | [currenjin/site-for-developers#276](https://github.com/currenjin/site-for-developers/pull/276) | docs: add Rapid-MLX to 로컬 AI 도구 |
| 2026-12-23 | [harry0703/MoneyPrinterTurbo#1952](https://github.com/harry0703/MoneyPrinterTurbo/pull/1952) | feat(llm): add Rapid-MLX local provider |
| 2026-12-23 | [machinewrapped/llm-subtrans#582](https://github.com/machinewrapped/llm-subtrans/pull/582) | Don't double the API version when the custom server address includes it |
| 2026-12-23 | [thClaws/thClaws#252](https://github.com/thClaws/thClaws/pull/252) | docs(providers): show Rapid-MLX settings for openai-compat |
| 2026-12-23 | [tontinton/maki#2095](https://github.com/tontinton/maki/pull/2095) | fix(providers): list a custom provider's models in headless sessions too 🤖🤖🤖 |
| 2026-12-24 | [Anil-matcha/open-skydive#750](https://github.com/Anil-matcha/open-skydive/pull/750) | Add a rapid-mlx: local provider and tell it apart from vLLM in doctor |
| 2026-12-24 | [DSXiangLi/DecryptPrompt#30](https://github.com/DSXiangLi/DecryptPrompt/pull/30) | Add Rapid-MLX to 开源框架 推理框架 |
| 2026-12-24 | [NPC-Worldwide/npcpy#494](https://github.com/NPC-Worldwide/npcpy/pull/494) | feat: add Rapid-MLX as a local provider and tell it apart from oMLX on port 8000 |
| 2026-12-24 | [career-ops-hq/career-ops#9286](https://github.com/career-ops-hq/career-ops/pull/9286) | docs(openai-eval): document Rapid-MLX as a local OpenAI-compatible server |
| 2026-12-24 | [dragonked2/alphacode#209](https://github.com/dragonked2/alphacode/pull/209) | fix(provider-doctor): let keyless OpenAI-compatible endpoints run catalog/full tiers |
| 2026-12-24 | [ggml-org/llama.vscode#306](https://github.com/ggml-org/llama.vscode/pull/306) | feat: add Rapid-MLX to the OpenAI-compatible provider picker (macOS) |
| 2026-12-24 | [jazzenchen/agent-hud-open#319](https://github.com/jazzenchen/agent-hud-open/pull/319) | Name a Rapid-MLX server behind a Claude Code session and read its window |
| 2026-12-24 | [sihyeong/Awesome-LLM-Inference-Engine#58](https://github.com/sihyeong/Awesome-LLM-Inference-Engine/pull/58) | Add Rapid-MLX to Open Source Inference Engines |
| 2026-12-24 | [yuhp/opencode-models-discovery#296](https://github.com/yuhp/opencode-models-discovery/pull/296) | feat: add Rapid-MLX model info format |
| 2026-12-25 | [BlackBeltTechnology/pi-agent-dashboard#1406](https://github.com/BlackBeltTechnology/pi-agent-dashboard/pull/1406) | fix(custom-provider-metadata): adopt max_model_len / context_window from /v1/models |
| 2026-12-25 | [EschatiaLabs/localdive#313](https://github.com/EschatiaLabs/localdive/pull/313) | feat(providers): detect rapid-mlx on port 8000 |
| 2026-12-25 | [QwenLM/qwen-code#21512](https://github.com/QwenLM/qwen-code/pull/21512) | docs(model-providers): explain matching local model id to /v1/models |
| 2026-12-25 | [Zhengqbbb/cz-git#271](https://github.com/Zhengqbbb/cz-git/pull/271) | fix(cz-git): strip trailing slash from `apiEndpoint` before appending /chat/completions |
| 2026-12-25 | [avante-corp/avante.nvim#3499](https://github.com/avante-corp/avante.nvim/pull/3499) | feat(providers): add rapid-mlx local provider preset |
| 2026-12-25 | [jianshuo/ccglass#73](https://github.com/jianshuo/ccglass/pull/73) | feat: add rapid-mlx local provider preset |
| 2026-12-25 | [study8677/repobrain#438](https://github.com/study8677/repobrain/pull/438) | fix(hub): let a custom endpoint run with a blank OPENAI_API_KEY |
| 2026-12-26 | [ThatGuySam/doesitarm#1196](https://github.com/ThatGuySam/doesitarm/pull/1196) | Add Rapid-MLX Desktop to Developer Tools |
| 2026-12-26 | [atomicstrata/llm-wiki-compiler#361](https://github.com/atomicstrata/llm-wiki-compiler/pull/361) | docs(providers): add Rapid-MLX example for the OpenAI-compatible provider |
| 2026-12-26 | [pgalko/BambooAI#66](https://github.com/pgalko/BambooAI/pull/66) | Fix REMOTE_VLLM with a trailing slash doubling /v1 |
| 2026-12-26 | [steven-jianhao-li/zotero-AI-Butler#477](https://github.com/steven-jianhao-li/zotero-AI-Butler/pull/477) | fix(openai-compat): 本地 OpenAI 兼容服务允许留空 API 密钥 |
| 2026-12-26 | [whiteguo233/OpenBiliClaw#386](https://github.com/whiteguo233/OpenBiliClaw/pull/386) | fix(llm): allow keyless openai_compatible instances for self-hosted servers |
| 2026-12-27 | [gridaco/grida#1289](https://github.com/gridaco/grida/pull/1289) | fix(ai-host): read the context window from OpenAI-compatible /models rows |
| 2026-12-28 | [AlexsJones/llmserve#88](https://github.com/AlexsJones/llmserve/pull/88) | fix: don't label a Rapid-MLX server on port 8000 as vLLM |
| 2026-12-28 | [FlorianBruniaux/claude-code-ultimate-guide#158](https://github.com/FlorianBruniaux/claude-code-ultimate-guide/pull/158) | docs(local-inference): run Claude Code against a local MLX server |
| 2026-12-28 | [HKUDS/DeepCode#446](https://github.com/HKUDS/DeepCode/pull/446) | fix(providers): read vLLM's max_model_len as the discovered context window |
| 2026-12-28 | [Niek/chatgpt-web#742](https://github.com/Niek/chatgpt-web/pull/742) | Make the custom provider work with keyless local servers |
| 2026-12-28 | [dreamshiftdev/dreamshift#8592](https://github.com/dreamshiftdev/dreamshift/pull/8592) | Custom endpoints list the models their server serves |
| 2026-12-28 | [nook-browser/Nook#448](https://github.com/nook-browser/Nook/pull/448) | feat(ai): list Rapid-MLX as a local provider in the default AI config |
| 2026-12-29 | [arcships/aimux#578](https://github.com/arcships/aimux/pull/578) | feat: add the Rapid-MLX OpenAI-compatible preset |
| 2026-12-29 | [chunkhound/chunkhound#665](https://github.com/chunkhound/chunkhound/pull/665) | docs(config): document Rapid-MLX as a local OpenAI-compatible LLM server |
| 2026-12-29 | [nishant-Tiwari24/notype#37](https://github.com/nishant-Tiwari24/notype/pull/37) | Fix /v1//chat/completions 404 when the provider base URL ends with a slash |
| 2026-12-29 | [willmiao/ComfyUI-Lora-Manager#1301](https://github.com/willmiao/ComfyUI-Lora-Manager/pull/1301) | fix(llm): allow keyless Custom OpenAI-compatible provider |
| 2026-12-30 | [LLPhant/LLPhant#592](https://github.com/LLPhant/LLPhant/pull/592) | Add RapidMlxConfig for the local OpenAI-compatible Rapid-MLX server |
| 2026-12-30 | [Lapis0x0/obsidian-yolo#684](https://github.com/Lapis0x0/obsidian-yolo/pull/684) | fix(llm): allow keyless presets on the OpenAI Responses API type |
| 2026-12-30 | [astaxie/TokenHub#468](https://github.com/astaxie/TokenHub/pull/468) | feat(catalog): add Rapid-MLX local provider |
| 2026-12-30 | [cheaper-inference/OmniRoute#21771](https://github.com/cheaper-inference/OmniRoute/pull/21771) | feat(providers): add Rapid-MLX local provider |
| 2026-12-30 | [realskyrin/capcap#278](https://github.com/realskyrin/capcap/pull/278) | fix(translation): allow custom OpenAI-compatible servers without an API key |
| 2026-12-30 | [ttop32/MouseTooltipTranslator#392](https://github.com/ttop32/MouseTooltipTranslator/pull/392) | Add Rapid-MLX as a local LLM provider preset |
