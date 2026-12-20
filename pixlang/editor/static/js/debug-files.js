// pixlang/editor/static/js/debug-files.js
// The read-only view of the files a paused program is in (IMPORTed or INCLUDEd
// ones): fetches the source the linker used, shows it in place of the edited
// file, and keeps the breakpoints of that file. The session logic stays in debug.js.

import { $, api, toast } from "./util.js";
import {
  createFileView, setDocText, getBreakpoints, setBreakpoints, toggleBreakpoint, setDebugLine,
  scrollToLine,
} from "./debug-editor.js";

/**
 * deps: sessionId(), languageExtensions(), loadBreakpoints(id), saveBreakpoints(id, list),
 * onBreakpointsChanged(id), onShown(), editedName(), toggle/condition handlers.
 */
export function createFileViewer(deps) {
  const F = { view: null, shown: null, sources: new Map(), token: 0 };
  const pane = () => $(".editor-pane");

  function ensureView() {
    if (!F.view) {
      F.view = createFileView($("#dbg-file-host"), deps.languageExtensions(), {
        toggle: (line) => toggleLine(line),
        condition: (line) => deps.editCondition(F.shown, line),
      });
    }
    return F.view;
  }

  async function fetchSource(id) {
    if (F.sources.has(id)) return F.sources.get(id);
    const sid = deps.sessionId();
    if (!sid) return null;
    const src = await api(`/api/debug/${sid}/source?file=${encodeURIComponent(id)}`);
    F.sources.set(id, src);
    return src;
  }

  function breakpointsFor(src, doc) {
    return deps.loadBreakpoints(src.file)
      .filter((b) => b.line >= 1 && b.line <= doc.lines)
      .map((b) => ({ line: b.line, condition: b.condition || null, verified: true }));
  }

  /** Show *id* with the band on *line* (or the accent band on *site* for a caller's frame). */
  async function show(id, line, { site = null } = {}) {
    const token = ++F.token;
    let src;
    try {
      src = await fetchSource(id);
    } catch (e) {
      if (token === F.token) { toast(`Cannot show ${id}: ${e.message}`, "err"); hide(); }
      return false;
    }
    if (!src || token !== F.token) return false;
    const view = ensureView();
    if (F.shown !== id) {
      setDocText(view, src.code);
      setBreakpoints(view, breakpointsFor(src, view.state.doc));
      F.shown = id;
    }
    pane().dataset.viewing = "file";
    $("#dbg-fileview").hidden = false;
    $("#dbg-fileview-path").textContent = src.path;
    $("#dbg-fileview-path").title = src.path;
    $("#dbg-fileview-back-name").textContent = deps.editedName();
    setDebugLine(view, line, site);
    scrollToLine(view, line || site, { center: true });
    deps.onShown();
    return true;
  }

  function hide() {
    F.token += 1;
    F.shown = null;
    delete pane().dataset.viewing;
    $("#dbg-fileview").hidden = true;
  }

  function reset() {
    hide();
    F.sources.clear();
  }

  function toggleLine(line) {
    const view = F.view;
    if (!view || !F.shown) return;
    const list = toggleBreakpoint(view, line);
    deps.saveBreakpoints(F.shown, list);
    deps.onBreakpointsChanged(F.shown, line, list.some((b) => b.line === line));
  }

  /** Replace the breakpoints of the shown file (condition edits). */
  function replaceBreakpoints(list) {
    setBreakpoints(F.view, list);
    deps.saveBreakpoints(F.shown, list);
    deps.onBreakpointsChanged(F.shown);
  }

  /** Set the breakpoints of the shown file from outside (the side view removed or edited one). */
  function setList(list) {
    if (!F.view || !F.shown) return;
    setBreakpoints(F.view, list.map((b) => ({ line: b.line, condition: b.condition || null, verified: true })));
  }

  /** Mark breakpoints the server found no statement for. */
  function applyFlags(flagged) {
    if (!F.view || !F.shown) return;
    const local = getBreakpoints(F.view.state);
    let dirty = false;
    const merged = local.map((b) => {
      const s = flagged.find((x) => x.file === F.shown && x.line === b.line);
      const verified = s ? s.verified : b.verified;
      if (verified !== b.verified) dirty = true;
      return { ...b, verified };
    });
    if (dirty) setBreakpoints(F.view, merged);
  }

  return {
    show, hide, reset, toggleLine, replaceBreakpoints, applyFlags, setBreakpoints: setList,
    shown: () => F.shown,
    view: () => F.view,
    cached: (id) => F.sources.get(id) || null,
    breakpoints: () => (F.view && F.shown ? getBreakpoints(F.view.state) : []),
  };
}
