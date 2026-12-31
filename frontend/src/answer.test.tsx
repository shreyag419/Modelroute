// @vitest-environment jsdom
import { it, expect, vi } from "vitest";
import { render } from "@testing-library/react";
import { receive } from "./Answer";
import Markdown from "./Markdown";

it("handles split UTF-8, multiple events and provider errors", async () => {
  const bytes = new TextEncoder().encode(
    '{"type":"delta","text":"✓"}\n{"type":"error","message":"timeout"}\n',
  );
  const stream = new ReadableStream({
    start(c) {
      for (const b of bytes) c.enqueue(Uint8Array.of(b));
      c.close();
    },
  });
  const update = vi.fn();
  await receive(new Response(stream), update);
  expect(update.mock.calls).toEqual([
    [{ type: "delta", text: "✓" }],
    [{ type: "error", message: "timeout" }],
  ]);
});
it("rejects unexpected EOF and non-success responses", async () => {
  await expect(receive(new Response(""), vi.fn())).rejects.toThrow(
    /interrupted/,
  );
  await expect(
    receive(new Response("busy", { status: 429 }), vi.fn()),
  ).rejects.toThrow(/unavailable/);
});
it("renders formatting without provider HTML, links or image loads", () => {
  const { container } = render(
    <Markdown
      text={
        "**Safe** [link](https://example.org) ![remote](https://example.org/pixel) <script>alert(1)</script>\n\n```python\nprint(42)\n```"
      }
    />,
  );
  expect(container.querySelector("strong")?.textContent).toBe("Safe");
  expect(container.querySelector("code.hljs")).toBeTruthy();
  expect(container.querySelector("img,a,script")).toBeNull();
});
