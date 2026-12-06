import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';

import {
  sanitizeWebUrl,
  sanitizeWebSources,
  resolveMessageSourceMode,
  resolveMessageWebSources,
  SOURCE_ATTRIBUTION_META,
} from '../src/lib/source-attribution.ts';

// Compile API module into network-free fetch harness (same pattern as c2-stop-and-lifecycle)
const apiSource = readFileSync(new URL('../src/lib/api.ts', import.meta.url), 'utf8')
  .replace('import { API_BASE_URL } from "./config";', 'const API_BASE_URL = "https://test-api.modal.run";');
const compiled = ts.transpileModule(apiSource, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { apiClient } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('sanitizeWebUrl accepts only safe http/https URLs and rejects dangerous schemes', () => {
  assert.equal(sanitizeWebUrl('https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html'), 'https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html');
  assert.equal(sanitizeWebUrl('http://example.com/path?a=1'), 'http://example.com/path?a=1');
  assert.equal(sanitizeWebUrl('javascript:alert(1)'), null);
  assert.equal(sanitizeWebUrl('JAVASCRIPT:alert(1)'), null);
  assert.equal(sanitizeWebUrl('data:text/html,<script>alert(1)</script>'), null);
  assert.equal(sanitizeWebUrl('vbscript:msgbox(1)'), null);
  assert.equal(sanitizeWebUrl('file:///etc/passwd'), null);
  assert.equal(sanitizeWebUrl('https://user:pass@example.com/secret'), null);
  assert.equal(sanitizeWebUrl('not-a-url'), null);
  assert.equal(sanitizeWebUrl(''), null);
});

test('sanitizeWebSources strips unsafe URLs, deduplicates normalized URLs, and assigns source_id', () => {
  const cleaned = sanitizeWebSources([
    { title: 'XSS', url: 'javascript:alert(1)', domain: 'evil.test' },
    { title: 'Data', url: 'data:text/html,hi', domain: 'evil.test' },
    { title: 'PyTorch ReLU', url: 'https://www.pytorch.org/docs/relu/', domain: 'pytorch.org' },
    { title: 'PyTorch ReLU Dup', url: 'https://pytorch.org/docs/relu#top', domain: 'pytorch.org' },
    { title: '', url: 'https://stanford.edu/notes/relu', domain: '' },
  ]);

  assert.equal(cleaned.length, 2);
  assert.equal(cleaned[0].source_id, 'web_1');
  assert.equal(cleaned[0].title, 'PyTorch ReLU');
  assert.equal(cleaned[0].domain, 'pytorch.org');
  assert.equal(cleaned[1].source_id, 'web_2');
  assert.equal(cleaned[1].domain, 'stanford.edu');
  assert.equal(cleaned[1].title, 'stanford.edu');
});

test('resolveMessageSourceMode distinguishes document, web, hybrid, and legacy/failed messages', () => {
  // Document RAG message
  const docMsg = {
    role: 'assistant',
    generation_status: 'completed',
    citations: [{ document_name: 'RNN.pdf', page_start: 2, page_end: 2, document_id: 'd1', chunk_id: 'c1', citation_label: '[RNN.pdf, p. 2]' }],
    generation_metadata: { source_mode: 'document', used_web_fallback: false },
  };
  assert.equal(resolveMessageSourceMode(docMsg), 'document');
  assert.equal(SOURCE_ATTRIBUTION_META.document.badge, 'From your document');
  assert.equal(SOURCE_ATTRIBUTION_META.document.notice, null);

  // Live SSE web fallback message
  const liveWebMsg = {
    role: 'assistant',
    generation_status: 'completed',
    used_web_fallback: true,
    source_mode: 'web',
    web_sources: [{ title: 'PyTorch ReLU', url: 'https://pytorch.org/relu', domain: 'pytorch.org' }],
  };
  assert.equal(resolveMessageSourceMode(liveWebMsg), 'web');
  assert.equal(SOURCE_ATTRIBUTION_META.web.badge, 'Web Search Answer');
  assert.equal(
    SOURCE_ATTRIBUTION_META.web.notice,
    'This information was not sufficiently covered in your uploaded document. The answer below is based on external web sources.'
  );

  // Reloaded persisted message with generation_metadata only
  const persistedWebMsg = {
    role: 'assistant',
    generation_status: 'completed',
    generation_metadata: {
      source_mode: 'web',
      used_web_fallback: true,
      web_sources: [
        { title: 'Unsafe', url: 'javascript:alert(1)', domain: 'bad.test' },
        { title: 'Stanford CS231n', url: 'https://cs231n.stanford.edu/relu', domain: 'cs231n.stanford.edu' },
      ],
    },
  };
  assert.equal(resolveMessageSourceMode(persistedWebMsg), 'web');
  const persistedSources = resolveMessageWebSources(persistedWebMsg);
  assert.equal(persistedSources.length, 1);
  assert.equal(persistedSources[0].url, 'https://cs231n.stanford.edu/relu');

  // Hybrid message (document + web)
  const hybridMsg = {
    role: 'assistant',
    generation_status: 'completed',
    citations: [{ document_name: 'RNN.pdf', page_start: 1, page_end: 1, document_id: 'd1', chunk_id: 'c1', citation_label: '[RNN.pdf, p. 1]' }],
    web_sources: [{ title: 'PyTorch ReLU', url: 'https://pytorch.org/relu', domain: 'pytorch.org' }],
  };
  assert.equal(resolveMessageSourceMode(hybridMsg), 'hybrid');
  assert.equal(SOURCE_ATTRIBUTION_META.hybrid.badge, 'Document + Web Sources');
  assert.ok(SOURCE_ATTRIBUTION_META.hybrid.notice);

  // Failed / legacy / user messages should not show a misleading provenance badge
  assert.equal(resolveMessageSourceMode({ role: 'assistant', generation_status: 'failed', content: 'Error' }), null);
  assert.equal(resolveMessageSourceMode({ role: 'assistant', generation_status: 'completed', content: 'Legacy message' }), null);
  assert.equal(resolveMessageSourceMode({ role: 'user', content: 'What is ReLU?' }), null);
});

test('apiClient.streamChat forwards source_mode, used_web_fallback, and sanitized web_sources on completed SSE', async () => {
  const original = globalThis.fetch;
  const sseBody = [
    'event: accepted',
    'data: {"generation_id":"gen-1","user_message_id":"u-1"}',
    '',
    'event: delta',
    'data: {"token":"ReLU is max(0, x)."}',
    '',
    'event: completed',
    'data: {"generation_id":"gen-1","assistant_message_id":"a-1","generation_status":"completed","content":"ReLU is max(0, x).","citations":[],"source_mode":"web","used_web_fallback":true,"web_sources":[{"title":"Evil","url":"javascript:alert(1)","domain":"evil.test"},{"title":"PyTorch ReLU","url":"https://pytorch.org/relu","domain":"pytorch.org"}]}',
    '',
    '',
  ].join('\n');

  globalThis.fetch = async () => new Response(sseBody, {
    status: 200,
    headers: { 'Content-Type': 'text/event-stream' },
  });

  let donePayload = null;
  try {
    await apiClient.streamChat(
      'conv-1',
      { content: 'What is ReLU?', active_document_id: 'doc-1' },
      'tok-abc',
      {
        onToken: () => {},
        onDone: (payload) => { donePayload = payload; },
        onError: (err) => { throw new Error(err); },
      }
    );
  } finally {
    globalThis.fetch = original;
  }

  assert.ok(donePayload);
  assert.equal(donePayload.source_mode, 'web');
  assert.equal(donePayload.used_web_fallback, true);
  assert.equal(donePayload.web_sources.length, 1);
  assert.equal(donePayload.web_sources[0].url, 'https://pytorch.org/relu');
});

test('ChatArea renders provenance badge, web fallback notice, and safe clickable web sources', () => {
  const chatArea = readFileSync(new URL('../src/components/ChatArea.tsx', import.meta.url), 'utf8');
  assert.match(chatArea, /resolveMessageSourceMode/);
  assert.match(chatArea, /resolveMessageWebSources/);
  assert.match(chatArea, /SOURCE_ATTRIBUTION_META/);
  assert.match(chatArea, /data-testid=\{`source-badge-\$\{sourceMode\}`\}/);
  assert.match(chatArea, /data-testid=\{`source-notice-\$\{sourceMode\}`\}/);
  assert.match(chatArea, /data-testid="web-sources-section"/);
  assert.match(chatArea, /target="_blank"/);
  assert.match(chatArea, /rel="noopener noreferrer"/);
  assert.match(chatArea, /ws\.domain/);
});
