#!/usr/bin/env node

const defaultUrl = process.env.LM_STUDIO_URL || 'http://127.0.0.1:1234';
const defaultModel = process.env.LM_STUDIO_MODEL || 'qwen/qwen3.5-9b';
const defaultSizes = [1000, 4000, 8000, 16000, 32000, 64000, 128000, 256000];

function parseArgs(argv) {
  const parsed = {
    url: defaultUrl,
    model: defaultModel,
    maxTokens: 512,
    timeoutMs: 120000,
    sizes: defaultSizes,
  };

  for (let index = 0; index < argv.length; index++) {
    const arg = argv[index];
    const next = argv[index + 1];

    if (arg === '--url' && next) {
      parsed.url = next;
      index++;
    } else if (arg === '--model' && next) {
      parsed.model = next;
      index++;
    } else if (arg === '--max-tokens' && next) {
      parsed.maxTokens = Number(next);
      index++;
    } else if (arg === '--timeout-ms' && next) {
      parsed.timeoutMs = Number(next);
      index++;
    } else if (arg === '--sizes' && next) {
      parsed.sizes = next
        .split(',')
        .map((value) => Number(value.trim()))
        .filter((value) => Number.isFinite(value) && value > 0);
      index++;
    }
  }

  return parsed;
}

function buildPrompt(size) {
  const chunk = 'LongChunkData ';
  return chunk.repeat(Math.ceil(size / chunk.length)).slice(0, size);
}

function estimateTokens(text) {
  return Math.ceil(text.length / 4);
}

async function runCase(config, size) {
  const prompt = buildPrompt(size);
  const content = `Read the full context below and reply with exactly OK.\n\n${prompt}`;
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), config.timeoutMs);
  const started = Date.now();

  try {
    const response = await fetch(`${config.url}/v1/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model: config.model,
        messages: [{ role: 'user', content }],
        max_tokens: config.maxTokens,
        stream: false,
        temperature: 0.1,
      }),
      signal: controller.signal,
    });

    const payload = await response.json();
    const seconds = ((Date.now() - started) / 1000).toFixed(1);

    if (!response.ok || payload.error) {
      return {
        promptChars: size,
        approxInputTokens: estimateTokens(content),
        seconds,
        finishReason: '',
        contentLength: 0,
        reasoningLength: 0,
        error: payload.error?.message || payload.error || `${response.status} ${response.statusText}`,
      };
    }

    const choice = payload.choices?.[0] || {};
    const message = choice.message || {};

    return {
      promptChars: size,
      approxInputTokens: estimateTokens(content),
      seconds,
      finishReason: choice.finish_reason || '',
      contentLength: typeof message.content === 'string' ? message.content.length : 0,
      reasoningLength: typeof message.reasoning_content === 'string' ? message.reasoning_content.length : 0,
      error: '',
    };
  } catch (error) {
    const seconds = ((Date.now() - started) / 1000).toFixed(1);
    return {
      promptChars: size,
      approxInputTokens: estimateTokens(content),
      seconds,
      finishReason: '',
      contentLength: 0,
      reasoningLength: 0,
      error: error instanceof Error ? error.message : String(error),
    };
  } finally {
    clearTimeout(timeoutId);
  }
}

function printResults(results) {
  console.table(results);

  const firstError = results.find((result) => result.error);
  if (firstError) {
    console.log(`\nFirst failing case: promptChars=${firstError.promptChars}, approxInputTokens=${firstError.approxInputTokens}`);
    console.log(`Error: ${firstError.error}`);
  }
}

async function main() {
  const config = parseArgs(process.argv.slice(2));

  console.log(`LM Studio URL: ${config.url}`);
  console.log(`Model: ${config.model}`);
  console.log(`max_tokens: ${config.maxTokens}`);
  console.log(`sizes: ${config.sizes.join(', ')}`);

  const results = [];
  for (const size of config.sizes) {
    results.push(await runCase(config, size));
  }

  printResults(results);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
});