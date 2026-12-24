/**
 * Minimal JavaScript / Three.js client example for EnterPlayer3 (`p3 serve`).
 *
 * Start the local inference server:
 *   p3 serve --port 7337 --weights flagship
 *
 * Then call `chooseAction()` directly from your Three.js / browser game loop (<2 ms)!
 */
export async function chooseAction(sessionId, bases, extras, ctx6, baseUrl = "http://127.0.0.1:7337") {
  const resp = await fetch(`${baseUrl}/choose`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, bases, extras, ctx6 }),
  });
  if (!resp.ok) throw new Error(`EnterPlayer3 server error: ${resp.status}`);
  return await resp.json(); // { action, probs, value, latency_ms }
}

export async function resetSession(sessionId, baseUrl = "http://127.0.0.1:7337") {
  await fetch(`${baseUrl}/reset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
}
