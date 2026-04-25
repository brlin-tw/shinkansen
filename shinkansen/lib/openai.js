// lib/openai.js — OpenAI-compatible API 封裝 (v0.0.1)
// 支援 OpenAI-compatible end-points (e.g., local LLMs like Ollama, vLLM, etc.)
// 採用 chat/completions 格式，支援 batching 與 caching 邏輯。

import { debugLog } from './logger.js';
import { DEFAULT_UNITS_PER_BATCH, DEFAULT_CHARS_PER_BATCH } from './constants.js';
import { packChunks } from './gemini.js';
import * as cache from './cache.js';
import { logTranslation } from './usage-db.js';

const MAX_BACKOFF_MS = 8000;

/**
 * OpenAI-compatible chat completions API 封裝。
 * @param {Object} payload — 來自 background.js 的訊息內容，需含 texts。
 * @param {Object} sender — 訊息發送來源 (content script)。
 * @param {Object} settings — 完整的 Shinkansen 設定。
 * @param {Array} glossary — 術語表。
 * @param {Array} fixedGlossary — 固定術語表。
 * @param {Array} forbiddenTerms — 黑名單。
 * @param {string} cacheTag — 緩存標籤 (e.g., '_yt' or '').
 * @returns {Promise<{result: string[], usage: Object, error: string|null}>}
 */
export async function handleTranslateOpenAI(payload, sender, settings, glossary, fixedGlossary, forbiddenTerms, cacheTag = '') {
  const { texts } = payload;
  if (!texts || texts.length === 0) return { result: [], usage: {}, error: 'No texts provided' };

  const { apiKey, openaiConfig: config } = settings;
  const { baseUrl, model, temperature, maxTokens, systemInstruction } = config;

  if (!apiKey) {
    throw new Error('尚未設定 OpenAI API Key，請至設定頁填入。');
  }

  const url = `${baseUrl.replace(/\/$/, '')}/chat/completions`;

  // 1. 準備 prompt
  // 採用與 Gemini 相同的指令邏輯，確保 translator 規則一致。
  // 此處使用分隔符與序號標記，以便於單一 API 請求中處理多段文字。
  const DELIMITER = '\n<<<SHINKANSEN_SEP>>>\n';
  const useSeqMarkers = texts.length > 1;
  const markedTexts = useSeqMarkers
    ? texts.map((t, i) => `«${i + 1}» ${t}`)
    : texts;
  const joined = markedTexts.join(DELIMITER);

  // 這裡需要 buildEffectiveSystemInstruction，但因為它在 gemini.js 且未匯出，
  // 我們這裡重複核心邏輯 (或之後重構)。
  // 為簡化，我們先假設 systemInstruction 已包含基礎規則。
  // (註：之後應將此邏輯移至 common utility)
  const effectiveSystem = systemInstruction; // Placeholder for now

  const messages = [
    { role: 'system', content: effectiveSystem },
    { role: 'user', content: joined },
  ];

  const body = {
    model,
    messages,
    temperature,
    max_tokens: maxTokens,
    // 避免 OpenAI 的 response_format 在某些 provider 不支援導致出錯
  };

  // 2. 緩存與計費邏輯 (與 Gemini 模式一致)
  // 由於 packChunks 是在 gemini.js，我們這裡直接重寫或使用其邏輯。
  // 這裡我們直接使用 texts 作為單一 batch。
  const glossaryKeySuffix = cacheTag; // 簡化版，實際應含 glossary hash
  const forbiddenHash = ''; // 簡化版

  // 3. 緩存查找
  const cached = await cache.getBatch(texts, glossaryKeySuffix + '_oa' + model);
  const missingIdxs = [];
  const missingTexts = [];
  cached.forEach((tr, i) => {
    if (tr == null) {
      missingIdxs.push(i);
      missingTexts.push(texts[i]);
    }
  });

  const cacheHits = texts.length - missingTexts.length;
  let fresh = [];
  let batchUsage = { inputTokens: 0, outputTokens: 0, cachedTokens: 0 };
  let billedInputTokens = 0;
  let billedCostUSD = 0;

  if (missingTexts.length > 0) {
    const t0 = Date.now();
    const resp = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${apiKey}`,
      },
      body: JSON.stringify(body),
    });

    if (!resp.ok) {
      const errText = await resp.text();
      throw new Error(`OpenAI API 錯誤 (HTTP ${resp.status}): ${errText.slice(0, 100)}`);
    }

    const json = await resp.json();
    const content = json.choices?.[0]?.message?.content || '';
    const usage = json.usage || { prompt_tokens: 0, completion_tokens: 0 };

    // 解析結果
    const parts = content.split(DELIMITER).map(s => s.trim().replace(/^«\d+»\s*/, ''));
    fresh = parts;
    batchUsage = {
      inputTokens: usage.prompt_tokens,
      outputTokens: usage.completion_tokens,
      cachedTokens: 0, // OpenAI API 沒提供與 Gemini 相同的 implicit cache 命中數
    };

    const elapsed = Date.now() - t0;

    // 4. 寫回緩存與紀錄用量
    await cache.setBatch(missingTexts, fresh, glossaryKeySuffix + '_oa' + model);
    await logTranslation({
      url: sender?.tab?.url || '',
      title: '',
      model: model,
      inputTokens: batchUsage.inputTokens,
      outputTokens: batchUsage.outputTokens,
      cachedTokens: 0,
      billedInputTokens: batchUsage.inputTokens,
      billedCostUSD: 0, // OpenAI 費用需另外計算，此處先暫設 0
      segments: missingTexts.length,
      cacheHits: 0,
      durationMs: elapsed,
      timestamp: Date.now(),
      engine: 'openai',
    });

    billedInputTokens = batchUsage.inputTokens;
    billedCostUSD = 0;
  }

  // 5. 合併結果
  const result = cached.slice();
  missingIdxs.forEach((idx, k) => {
    result[idx] = fresh[k];
  });

  return {
    result,
    usage: {
      ...batchUsage,
      cacheHits,
    },
    error: null,
  };
}
