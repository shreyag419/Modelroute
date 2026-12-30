// @vitest-environment jsdom
import { describe, it, expect, vi, afterEach } from "vitest";
import { render, fireEvent, screen, cleanup } from "@testing-library/react";
import { ModeSelect, SessionEditor } from "./components";
import { History } from "./pages";
afterEach(cleanup);
describe("Console", () => {
  it("keeps research policies offline", () => {
    const change = vi.fn();
    render(<ModeSelect mode="balanced" onChange={change} />);
    expect(screen.getAllByRole("option")).toHaveLength(3);
    fireEvent.change(screen.getByRole("combobox"), {
      target: { value: "maximum" },
    });
    expect(change).toHaveBeenCalledWith("maximum");
  });
  it("starts with the validated pacing defaults", () => {
    render(<SessionEditor sessions={[]} change={() => {}} />);
    expect(
      screen
        .getAllByRole("spinbutton")
        .map((x) => (x as HTMLInputElement).value),
    ).toEqual(["100", "0.015", "0.5"]);
  });
  it("does not imply requests in an empty workspace", () => {
    render(<History items={[]} />);
    expect(screen.getByText(/No decisions yet/)).toBeTruthy();
    expect(screen.getByText("CSV").hasAttribute("disabled")).toBe(true);
  });
});
