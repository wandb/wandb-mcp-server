/** Decode the JSON-returning helper tools used by the conversation and Insights Apps. */
export function readJsonToolResult(result: {
  structuredContent?: unknown;
  content?: ReadonlyArray<{ type: string; text?: string }>;
}): { ok: true; data: unknown } | { ok: false; message: string } {
  const text = result.content?.find((block) => block.type === "text")?.text;
  const structured = result.structuredContent;
  let encoded = text;
  if (structured !== undefined) {
    // FastMCP publishes a typed string as { result: string } and repeats that string in content.
    // Rich Apps have a separate text projection. A native object may also own a result field.
    if (
      structured === null ||
      typeof structured !== "object" ||
      Object.keys(structured).length !== 1 ||
      !("result" in structured) ||
      typeof structured.result !== "string" ||
      (text !== undefined && text !== structured.result)
    ) {
      return { ok: true, data: structured };
    }
    encoded = structured.result;
  }
  if (encoded === undefined) return { ok: true, data: {} };
  try {
    const data: unknown = JSON.parse(encoded);
    if (data && typeof data === "object" && "error" in data && data.error) {
      const message = "message" in data && typeof data.message === "string" ? data.message : "Server tool returned an error.";
      return { ok: false, message };
    }
    return { ok: true, data };
  } catch {
    return { ok: false, message: "The server returned an unreadable JSON result." };
  }
}
