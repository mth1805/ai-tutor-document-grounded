import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';

// Compile API module into network-free fetch harness
const apiSource = readFileSync(new URL('../src/lib/api.ts', import.meta.url), 'utf8')
  .replace('import { API_BASE_URL } from "./config";', 'const API_BASE_URL = "https://test-api.modal.run";');
const compiled = ts.transpileModule(apiSource, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { apiClient } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('cancelChatGeneration sends POST to /chat/{generationId}/cancel with bearer auth and returns server status', async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return new Response(
      JSON.stringify({ generation_id: 'gen-123', status: 'completed', assistant_message_id: 'msg-999' }),
      { status: 200, headers: { 'Content-Type': 'application/json' } }
    );
  };
  try {
    const res = await apiClient.cancelChatGeneration('conv-1', 'gen-123', 'tok-abc');
    assert.equal(calls.length, 1);
    assert.equal(calls[0].url, 'https://test-api.modal.run/api/v1/conversations/conv-1/chat/gen-123/cancel');
    assert.equal(calls[0].options.method, 'POST');
    assert.equal(calls[0].options.headers.Authorization, 'Bearer tok-abc');
    assert.equal(res.status, 'completed');
    assert.equal(res.assistant_message_id, 'msg-999');
  } finally {
    globalThis.fetch = original;
  }
});

test('ChatArea scopes streaming spinner to activeAsstMsgId and reconciles server state on Stop race', () => {
  const chatArea = readFileSync(new URL('../src/components/ChatArea.tsx', import.meta.url), 'utf8');
  // Streaming indicator must be scoped to activeAsstMsgId, not any empty assistant bubble
  assert.match(chatArea, /msg\.id === activeAsstMsgId && !msg\.content/);
  // Stop handler awaits server cancellation and checks for cancel_requested vs terminal states
  assert.match(chatArea, /const result = await apiClient\.cancelChatGeneration\(conversationId, genId, token\)/);
  assert.match(chatArea, /result\.status === "cancel_requested"/);
  assert.match(chatArea, /await fetchMessages\(\)/);
  // Stop button prevents duplicate cancel requests while stopping
  assert.match(chatArea, /disabled=\{isStopping\}/);
});
