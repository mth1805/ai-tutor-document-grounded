import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import ts from 'typescript';
import { resolveApiBaseUrl, validateHostedSupabase } from '../src/lib/public-config.mjs';

test('API configuration permits localhost only locally and requires valid HTTPS in production', () => {
  // Local development defaults to http://localhost:8000
  assert.equal(resolveApiBaseUrl(), 'http://localhost:8000');
  assert.equal(resolveApiBaseUrl('http://localhost:8000/'), 'http://localhost:8000');
  assert.equal(resolveApiBaseUrl(undefined, 'http://localhost:8000/'), 'http://localhost:8000');

  // Local development browser origins
  assert.equal(resolveApiBaseUrl(undefined, undefined, { browserHostname: 'localhost' }), 'http://localhost:8000');
  assert.equal(resolveApiBaseUrl('http://localhost:8000/', undefined, { browserHostname: '127.0.0.1' }), 'http://localhost:8000');

  // Local container build override (Docker)
  assert.equal(resolveApiBaseUrl('http://localhost:8000/', undefined, { production: true, allowLocal: true }), 'http://localhost:8000');

  // Production requires valid HTTPS and uses NEXT_PUBLIC_API_BASE_URL
  assert.equal(resolveApiBaseUrl('https://test-api.modal.run///', undefined, { production: true }), 'https://test-api.modal.run');
  assert.equal(resolveApiBaseUrl('https://test-api.modal.run///', undefined, { hosted: true }), 'https://test-api.modal.run');
  assert.equal(resolveApiBaseUrl('https://test-api.modal.run///', undefined, { browserHostname: 'ai-tutor.vercel.app' }), 'https://test-api.modal.run');
  assert.equal(resolveApiBaseUrl(undefined, 'https://test-api.modal.run'), 'https://test-api.modal.run');

  // Production must not silently fall back to localhost
  assert.throws(() => resolveApiBaseUrl(undefined, undefined, { production: true }), /required for production/);
  assert.throws(() => resolveApiBaseUrl('', undefined, { production: true }), /required for production/);
  assert.throws(() => resolveApiBaseUrl(undefined, undefined, { hosted: true }), /required for production/);
  assert.throws(() => resolveApiBaseUrl(undefined, undefined, { browserHostname: 'ai-tutor.vercel.app' }), /required for production/);

  // http://localhost:8000 is forbidden in production
  assert.throws(() => resolveApiBaseUrl('http://localhost:8000/', undefined, { production: true }), /allowed only in local development/);
  assert.throws(() => resolveApiBaseUrl('http://localhost:8000/', undefined, { hosted: true }));
  assert.throws(() => resolveApiBaseUrl('http://localhost:8000/', undefined, { browserHostname: 'ai-tutor.vercel.app' }), /allowed only in local development/);

  // Rejection of invalid origins in production and hosted
  for (const value of [undefined, '', 'http://localhost:8000', 'https://127.0.0.1', '/api', 'http://test-api.modal.run', 'https://user:password@test.invalid', 'https://test.invalid/api', 'https://test.invalid?key=x']) {
    assert.throws(() => resolveApiBaseUrl(value, undefined, { hosted: true }));
    assert.throws(() => resolveApiBaseUrl(value, undefined, { production: true }));
  }

  // Conflict between primary and legacy variables
  assert.throws(() => resolveApiBaseUrl('https://a.invalid', 'https://b.invalid'), /conflict/);
});

test('hosted Supabase rejects missing, placeholder and privileged credentials', () => {
  const jwt = (role) => `header.${Buffer.from(JSON.stringify({ role })).toString('base64url')}.signature`;
  validateHostedSupabase('https://test.supabase.co', jwt('anon'));
  validateHostedSupabase('https://test.supabase.co', 'sb_publishable_test');
  for (const key of [undefined, '', 'placeholder-anon-key', 'sb_secret_test', jwt('service_role'), jwt('authenticated'), 'malformed']) {
    assert.throws(() => validateHostedSupabase('https://test.supabase.co', key));
  }
  assert.throws(() => validateHostedSupabase('http://test.supabase.co', jwt('anon')));
});

// Compile the actual API module into a network-free fetch harness.
const source = readFileSync(new URL('../src/lib/api.ts', import.meta.url), 'utf8')
  .replace('import { API_BASE_URL } from "./config";', 'const API_BASE_URL = "https://test-api.modal.run";');
const compiled = ts.transpileModule(source, { compilerOptions: { module: ts.ModuleKind.ESNext } }).outputText;
const { apiClient, resolveMessageWebSources } = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('REST and multipart uploads send bearer tokens to the direct backend origin', async () => {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, options) => {
    calls.push({ url, options });
    return new Response('{}', { headers: { 'Content-Type': 'application/json' } });
  };
  try {
    await apiClient.listWorkspaces('test-token');
    await apiClient.uploadDocument('workspace', new File(['%PDF-'], 'test.pdf'), 'test-token');
    assert.equal(calls[0].url, 'https://test-api.modal.run/api/v1/workspaces');
    assert.equal(calls[1].url, 'https://test-api.modal.run/api/v1/workspaces/workspace/documents');
    for (const call of calls) assert.equal(call.options.headers.Authorization, 'Bearer test-token');
    assert.equal(calls[1].options.headers['Content-Type'], undefined);
    assert.ok(calls[1].options.body instanceof FormData);
  } finally { globalThis.fetch = original; }
});

test('SSE delivers split UTF-8 tokens incrementally and handles disconnect and stop', async () => {
  const original = globalThis.fetch;
  let controller;
  const abort = new AbortController();
  globalThis.fetch = async (url, options) => {
    assert.equal(url, 'https://test-api.modal.run/api/v1/conversations/conversation/chat');
    assert.equal(options.headers.Authorization, 'Bearer test-token');
    assert.equal(options.signal, abort.signal);
    return new Response(new ReadableStream({ start(value) { controller = value; } }));
  };
  try {
    let resolveToken;
    const tokenReceived = new Promise((resolve) => { resolveToken = resolve; });
    const tokens = [];
    let terminalPayload;
    const pending = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {
      onToken: (token) => { tokens.push(token); resolveToken(); },
      onDone: (payload) => { terminalPayload = payload; },
    }, abort.signal);
    const bytes = new TextEncoder().encode('event: token\ndata: {"token":"Việt"}\n\n');
    for (const byte of bytes) controller.enqueue(new Uint8Array([byte]));
    await tokenReceived;
    assert.deepEqual(tokens, ['Việt']);
    controller.enqueue(new TextEncoder().encode('event: done\ndata: {"content":"Việt"}\n\n'));
    controller.close();
    await pending;
    assert.equal(terminalPayload.content, tokens[0]);
    const disconnected = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {}, abort.signal);
    controller.close();
    await assert.rejects(disconnected, /before completion/);
    const stopped = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {}, abort.signal);
    abort.abort();
    controller.error(new DOMException('Aborted', 'AbortError'));
    await stopped;
  } finally { globalThis.fetch = original; }
});

test('SSE error carries failed completion state and EOF never calls onDone', async () => {
  const original = globalThis.fetch;
  let controller;
  globalThis.fetch = async () => new Response(new ReadableStream({ start(value) { controller = value; } }));
  try {
    let errorTerminal;
    const failed = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {
      onError: (_message, terminal) => { errorTerminal = terminal; },
    });
    controller.enqueue(new TextEncoder().encode('event: error\ndata: {"error":"failed","generation_status":"failed","message_id":"m1"}\n\n'));
    controller.close();
    await failed;
    assert.equal(errorTerminal.generation_status, 'failed');
    assert.equal(errorTerminal.message_id, 'm1');

    let doneCalled = false;
    const eof = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {
      onDone: () => { doneCalled = true; },
    });
    controller.close();
    await assert.rejects(eof, /before completion/);
    assert.equal(doneCalled, false);

    let incompleteStatus;
    const incomplete = apiClient.streamChat('conversation', { content: 'hello' }, 'test-token', {
      onDone: (payload) => { incompleteStatus = payload.generation_status; },
    });
    controller.enqueue(new TextEncoder().encode('event: done\ndata: {"generation_status":"incomplete"}\n\n'));
    controller.close();
    await incomplete;
    assert.equal(incompleteStatus, 'incomplete');
  } finally { globalThis.fetch = original; }
});

test('C2 async SSE incomplete and interrupted events invoke onDone without triggering generic onError', async () => {
  const original = globalThis.fetch;
  let controller;
  globalThis.fetch = async () => new Response(new ReadableStream({ start(value) { controller = value; } }));
  try {
    let donePayload = null;
    let errorCalled = false;
    const incompleteRun = apiClient.streamChat('conversation', { content: 'long question' }, 'test-token', {
      onDone: (payload) => { donePayload = payload; },
      onError: () => { errorCalled = true; },
    });
    controller.enqueue(new TextEncoder().encode(
      'event: accepted\ndata: {"generation_id":"g1","status":"accepted"}\n\n' +
      'event: incomplete\ndata: {"generation_id":"g1","status":"incomplete","message_id":"m-inc","content":"Partial answer [Doc: notes.pdf, p. 1].","citations":[{"document_name":"notes.pdf","page_start":1,"page_end":1}],"generation_status":"incomplete","generation_metadata":{"finish_reason":"MAX_TOKENS"}}\n\n'
    ));
    controller.close();
    await incompleteRun;
    assert.equal(errorCalled, false);
    assert.equal(donePayload.generation_status, 'incomplete');
    assert.equal(donePayload.message_id, 'm-inc');
    assert.equal(donePayload.content, 'Partial answer [Doc: notes.pdf, p. 1].');
    assert.equal(donePayload.generation_metadata.finish_reason, 'MAX_TOKENS');

    let interruptedPayload = null;
    let interruptedErrCalled = false;
    const interruptedRun = apiClient.streamChat('conversation', { content: 'timed out' }, 'test-token', {
      onDone: (payload) => { interruptedPayload = payload; },
      onError: () => { interruptedErrCalled = true; },
    });
    controller.enqueue(new TextEncoder().encode(
      'event: accepted\ndata: {"generation_id":"g2","status":"accepted"}\n\n' +
      'event: interrupted\ndata: {"generation_id":"g2","status":"interrupted","message_id":"m-int","content":"Partial before timeout.","citations":[],"generation_status":"interrupted","generation_metadata":{"error_type":"LLMTimeoutError"}}\n\n'
    ));
    controller.close();
    await interruptedRun;
    assert.equal(interruptedErrCalled, false);
    assert.equal(interruptedPayload.generation_status, 'interrupted');
    assert.equal(interruptedPayload.content, 'Partial before timeout.');
    assert.equal(interruptedPayload.generation_metadata.error_type, 'LLMTimeoutError');

    let failedErr = null;
    let failedTerminal = null;
    let failedDoneCalled = false;
    const failedRun = apiClient.streamChat('conversation', { content: 'fail' }, 'test-token', {
      onDone: () => { failedDoneCalled = true; },
      onError: (msg, terminal) => { failedErr = msg; failedTerminal = terminal; },
    });
    controller.enqueue(new TextEncoder().encode(
      'event: accepted\ndata: {"generation_id":"g3","status":"accepted"}\n\n' +
      'event: failed\ndata: {"generation_id":"g3","status":"failed","message_id":"m-fail","content":"The response could not be generated.","error":"The response could not be generated.","generation_status":"failed","generation_metadata":{"error_type":"LLMQuotaError","error_code":429}}\n\n'
    ));
    controller.close();
    await failedRun;
    assert.equal(failedDoneCalled, false);
    assert.equal(failedErr, 'The response could not be generated.');
    assert.equal(failedTerminal.generation_status, 'failed');
    assert.equal(failedTerminal.generation_metadata.error_code, 429);
  } finally { globalThis.fetch = original; }
});

test('ChatArea renders distinct status notices for incomplete and interrupted responses', () => {
  const chatAreaSource = readFileSync(new URL('../src/components/ChatArea.tsx', import.meta.url), 'utf8');
  assert.match(chatAreaSource, /msg\.generation_status && msg\.generation_status !== "completed"/);
  assert.match(chatAreaSource, /msg\.generation_status === "incomplete" && "This answer is incomplete\."/);
  assert.match(chatAreaSource, /msg\.generation_status === "interrupted" && "Generation was interrupted\. This answer may be incomplete\."/);
  assert.match(chatAreaSource, /msg\.generation_status === "blocked" && "Generation was blocked\."/);
  assert.match(chatAreaSource, /msg\.generation_status === "failed" && "Generation failed\."/);
  assert.match(chatAreaSource, /msg\.generation_status === "unverified" && "Completion could not be verified\."/);
  assert.match(chatAreaSource, /resolveMessageWebSources\(msg\)|msg\.generation_metadata\?\.web_sources/);
  assert.match(chatAreaSource, /generation_status: "interrupted"/);
});

test('M1: persisted web_sources in generation_metadata restore after reload', async () => {
  const reloadedFromHistory = {
    generation_metadata: {
      finish_reason: 'STOP',
      web_sources: [
        { source_type: 'web', title: 'MDN Docs', url: 'https://developer.mozilla.org', domain: 'developer.mozilla.org', snippet: 'Reference' },
      ],
    },
  };
  const resolved = resolveMessageWebSources(reloadedFromHistory);
  assert.equal(resolved.length, 1);
  assert.equal(resolved[0].domain, 'developer.mozilla.org');
  assert.equal(resolved[0].url, 'https://developer.mozilla.org');

  const liveMessage = {
    web_sources: [{ source_type: 'web', title: 'Live', url: 'https://live.example', domain: 'live.example', snippet: 'Live' }],
    generation_metadata: reloadedFromHistory.generation_metadata,
  };
  assert.equal(resolveMessageWebSources(liveMessage)[0].domain, 'live.example');
});

test('M3 & L1: blocked SSE avoids duplicate onError and duplicate terminal events fire at most once', async () => {
  const original = globalThis.fetch;
  try {
    let controller;
    globalThis.fetch = async () => new Response(new ReadableStream({ start(c) { controller = c; } }), {
      status: 200, headers: { 'content-type': 'text/event-stream' },
    });
    const donePayloads = [];
    const errorCalls = [];
    const blockedRun = apiClient.streamChat('c-block', { content: 'q' }, 'tok', {
      onDone(payload) { donePayloads.push(payload); },
      onError(msg, terminal) { errorCalls.push({ msg, terminal }); },
    });
    await new Promise((r) => setTimeout(r, 0));
    controller.enqueue(new TextEncoder().encode(
      'event: accepted\ndata: {"generation_id":"g-blk","status":"accepted"}\n\n' +
      'event: failed\ndata: {"generation_id":"g-blk","status":"failed","message_id":"m-blk","content":"Blocked by safety filter.","error":"Blocked by safety filter.","generation_status":"blocked","generation_metadata":{"finish_reason":"SAFETY"}}\n\n' +
      'event: failed\ndata: {"generation_id":"g-blk","status":"failed","message_id":"m-blk","content":"Duplicate","error":"Duplicate","generation_status":"failed"}\n\n'
    ));
    controller.close();
    await blockedRun;
    assert.equal(donePayloads.length, 1);
    assert.equal(donePayloads[0].generation_status, 'blocked');
    assert.equal(donePayloads[0].generation_metadata.finish_reason, 'SAFETY');
    assert.equal(errorCalls.length, 0);

    // Duplicate completed + error frames on a single stream invoke terminal callback at most once
    const dupDone = [];
    const dupErr = [];
    const dupRun = apiClient.streamChat('c-dup', { content: 'q' }, 'tok', {
      onDone(payload) { dupDone.push(payload); },
      onError(msg) { dupErr.push(msg); },
    });
    await new Promise((r) => setTimeout(r, 0));
    controller.enqueue(new TextEncoder().encode(
      'event: completed\ndata: {"generation_id":"g-dup","status":"completed","message_id":"m-1","content":"First","citations":[],"generation_status":"completed"}\n\n' +
      'event: completed\ndata: {"generation_id":"g-dup","status":"completed","message_id":"m-2","content":"Second","citations":[],"generation_status":"completed"}\n\n' +
      'event: failed\ndata: {"generation_id":"g-dup","status":"failed","error":"Late error"}\n\n'
    ));
    controller.close();
    await dupRun;
    assert.equal(dupDone.length, 1);
    assert.equal(dupDone[0].message_id, 'm-1');
    assert.equal(dupErr.length, 0);
  } finally { globalThis.fetch = original; }
});

test('L-2: completed, incomplete, and interrupted SSE events forward solver metadata to onDone', async () => {
  const original = globalThis.fetch;
  try {
    const solverMeta = { used: true, type: 'math', operation: 'solve_equation', verified: true };
    for (const eventType of ['completed', 'incomplete', 'interrupted']) {
      let controller;
      globalThis.fetch = async () => new Response(new ReadableStream({ start(c) { controller = c; } }), {
        status: 200, headers: { 'content-type': 'text/event-stream' },
      });
      const donePayloads = [];
      const errorCalls = [];
      const run = apiClient.streamChat(`c-${eventType}`, { content: 'solve x^2 - 4 = 0' }, 'tok', {
        onDone(payload) { donePayloads.push(payload); },
        onError(msg) { errorCalls.push(msg); },
      });
      await new Promise((r) => setTimeout(r, 0));
      controller.enqueue(new TextEncoder().encode(
        `event: accepted\ndata: {"generation_id":"g-${eventType}","status":"accepted"}\n\n` +
        `event: ${eventType}\ndata: ${JSON.stringify({
          generation_id: `g-${eventType}`,
          status: eventType,
          message_id: `m-${eventType}`,
          content: `Answer (${eventType})`,
          citations: [],
          solver: solverMeta,
          generation_status: eventType,
          generation_metadata: { finish_reason: eventType === 'incomplete' ? 'MAX_TOKENS' : 'STOP', solver: solverMeta },
        })}\n\n` +
        `event: ${eventType}\ndata: ${JSON.stringify({
          generation_id: `g-${eventType}`,
          status: eventType,
          message_id: `m-dup-${eventType}`,
          content: 'Duplicate',
          citations: [],
          solver: { used: false, type: 'math', verified: false },
          generation_status: eventType,
        })}\n\n`
      ));
      controller.close();
      await run;
      assert.equal(errorCalls.length, 0);
      assert.equal(donePayloads.length, 1);
      assert.equal(donePayloads[0].generation_status, eventType);
      assert.deepEqual(donePayloads[0].solver, solverMeta);
    }
  } finally { globalThis.fetch = original; }
});
