# Examples how to use genai

Generated from first-line comments by `scripts/update_agents_file_index.py`. Do not edit below the heading.

- `README.md`: Ready to run examples
- `aud-img-txt_to_embed/main.go`: Embed text, an image and audio into a shared vector space.
- `aud-txt_to_txt/main.go`: Analyze an audio file.
- `img-txt_to_decisions_local/main.go`: Ask typed decision questions about an image and its text context.
- `img-txt_to_img-txt/main.go`: Leverage the content.jpg file generated in txt_to_img example to ask
- `img-txt_to_img/main.go`: Edit an image with a prompt. Leverage the content.jpg file generated in
- `img-txt_to_txt/main.go`: Analyze a picture provided as an URL. The response is streamed out the
- `img-txt_to_txt_local/main.go`: Analyze a picture. The response is streamed out the console as the reply
- `img-txt_to_vid/main.go`: Leverage the content.jpg file generated in txt_to_img example to ask
- `txt_to_decisions/main.go`: Ask a yes/no, a choice and a score question about one state at once.
- `txt_to_decisions_local/main.go`: Ask typed decision questions about a ticket using a local Kev-4B model.
- `txt_to_img/main.go`: Use Together.AI's free (!) image generation albeit with low rate limit.
- `txt_to_txt_any/main.go`: Let the user chose the provider by name.
- `txt_to_txt_citations/main.go`: Send entire documents and leverage providers which support automatic citations
- `txt_to_txt_decode-json/main.go`: Tell the LLM to use a specific Go struct to determine the JSON schema to
- `txt_to_txt_logprobs/main.go`: Retrieve the logprobs.
- `txt_to_txt_oauth2_codex/main.go`: Authenticate with Codex's saved ChatGPT subscription and call GPT-6 Luna
- `txt_to_txt_oauth2_gemini/main.go`: Demonstrates a full OAuth2 Authorization Code flow with PKCE to
- `txt_to_txt_quota/main.go`: Prints the tokens processed and generated for the request and the remaining quota if the provider supports
- `txt_to_txt_stream/main.go`: This selects a good default model based on Anthropic's currently published
- `txt_to_txt_sync/main.go`: This selects a good default model based on Anthropic's currently published
- `txt_to_txt_sync_multi/main.go`: This selects a good default model based on OpenAI's currently published
- `txt_to_txt_thinking/main.go`: This selects a model that output reasoning tokens.
- `txt_to_txt_tool-manual/main.go`: A LLM can both retrieve information and act on its environment through tool
- `txt_to_txt_tool-stream/main.go`: Leverage a thinking model to see the reasoning process while trying to use
- `txt_to_txt_tool-sync/main.go`: A LLM can both retrieve information and act on its environment through tool
- `txt_to_txt_websearch-stream/main.go`: Use a websearch provider.
- `txt_to_txt_websearch-sync/main.go`: Use a websearch provider.
- `vid-txt_to_txt/main.go`: Run vision to analyze a video.
