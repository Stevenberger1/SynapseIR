"use strict";
const joint = {
  fully_satisfies: "Full satisfaction", verified_partial: "Partial satisfaction",
  incompatible: "Contradiction", insufficient_evidence: "Insufficient evidence", ambiguous_scope: "Ambiguous requirements"
};
const requirementLabels = {supported: "Supported", contradicted: "Contradicted", unknown: "Insufficient evidence", ambiguous: "Ambiguous"};
const $ = id => document.getElementById(id);
const storage = "synapseir-review:" + packet.packet + ":" + packet.role;
let index = 0;
let answers = new Map();
function element(tag, value, parent, className) {
  const node = document.createElement(tag);
  if (value !== undefined) node.textContent = value;
  if (className) node.className = className;
  if (parent) parent.append(node);
  return node;
}
function labelControl(parent, title, control) {
  const label = element("label", title, parent, "block");
  label.append(document.createElement("br"), control);
}
function select(options, value) {
  const node = element("select", undefined, null, "wide");
  node.append(new Option("Choose a verdict", ""));
  for (const [key, text] of Object.entries(options)) node.append(new Option(text, key));
  node.value = value || "";
  return node;
}
function prose(text) { return text.replace(/\s+/gu, " ").trim(); }
function ready(vote, item) {
  if (!(vote && Object.hasOwn(joint, vote.label) && vote.evidence.trim()
    && vote.requirements.every(r => Object.hasOwn(requirementLabels, r.label)
      && (["unknown", "ambiguous"].includes(r.label) || (r.evidence.trim()
      && (!packet.strict_evidence || prose(item.passage).includes(prose(r.evidence)))))))) return false;
  const cells = vote.requirements.map(r => r.label);
  if (vote.label === "fully_satisfies") return cells.every(label => label === "supported");
  if (vote.label === "incompatible") return cells.includes("contradicted") || cells.every(label => label === "supported");
  if (vote.label === "ambiguous_scope") return cells.includes("ambiguous");
  if (vote.label === "verified_partial") return cells.includes("supported") && cells.includes("unknown")
    && !cells.includes("contradicted") && !cells.includes("ambiguous");
  return true;
}
function exportData() {
  return {packet: packet.packet, role: packet.role, reviewer: $("reviewer").value.trim(),
    confirmed: $("confirmed").checked, votes: [...answers.values()]};
}
function status(text) { $("status").textContent = text; }
function refresh() {
  const complete = packet.items.filter(item => ready(answers.get(item.id), item)).length;
  $("progress").textContent = complete + " of " + packet.items.length + " completed";
  for (const [i, item] of packet.items.entries()) {
    $("pick").options[i].textContent = (i + 1) + (ready(answers.get(item.id), item) ? " — complete" : "");
  }
}
function persist() {
  try { localStorage.setItem(storage, JSON.stringify(exportData())); }
  catch { status("Browser storage is unavailable. Save a draft file before closing."); }
  refresh();
}
function restore(data) {
  if (data.packet !== packet.packet || data.role !== packet.role || !Array.isArray(data.votes)) {
    throw new Error("This file belongs to a different packet or role.");
  }
  const expected = new Map(packet.items.map(item => [item.id, item]));
  const rebuilt = new Map();
  for (const vote of data.votes) {
    if (!expected.has(vote.id) || rebuilt.has(vote.id) || typeof vote.evidence !== "string"
        || !Array.isArray(vote.requirements) || vote.requirements.length !== expected.get(vote.id).requirements.length
        || vote.requirements.some(mark => !mark || typeof mark.evidence !== "string")) {
      throw new Error("The draft contains an invalid item.");
    }
    rebuilt.set(vote.id, vote);
  }
  answers = rebuilt;
  $("reviewer").value = data.reviewer || "";
  $("confirmed").checked = data.confirmed === true;
}
function render() {
  const root = $("item");
  root.replaceChildren();
  $("prev").disabled = index === 0;
  $("next").disabled = index + 1 >= packet.items.length;
  $("pick").disabled = packet.items.length === 0;
  if (!packet.items.length) {
    element("p", "Both reviewers agreed on all verdicts. Confirm their decisions and export your return.", root);
    refresh();
    return;
  }
  $("pick").value = index;
  const item = packet.items[index];
  const vote = answers.get(item.id) || {
    id: item.id, label: "", evidence: "", requirements: item.requirements.map(() => ({label: "", evidence: ""}))
  };
  const source = element("section", undefined, root);
  element("h2", "Conversation", source);
  element("pre", item.conversation, source);
  element("h2", "Archived document passage", source);
  const url = new URL(item.url);
  if (url.protocol === "https:") {
    const link = element("a", item.url, source);
    link.href = url.href; link.target = "_blank"; link.rel = "noopener noreferrer";
  }
  const meta = item.provenance;
  element("p", [
    "Version: " + (meta.version || "release not recorded"),
    meta.source_revision && "Source revision: " + meta.source_revision,
    meta.archive_revision && "Archive revision: " + meta.archive_revision,
    meta.archived_url && "Archive URL: " + meta.archived_url,
    meta.capture_time && "Capture: " + meta.capture_time,
    "Passage SHA-256: " + meta.passage_sha256
  ].filter(Boolean).join(" · "), source, "meta");
  const passage = element("pre", item.passage, source, "passage");
  passage.tabIndex = 0;
  if (meta.document_sha256 && packet.documents?.[meta.document_sha256]) {
    const details = element("details", undefined, source);
    element("summary", "Read the archived source", details);
    details.addEventListener("toggle", () => {
      if (details.open && !details.querySelector("pre")) {
        const text = element("pre", packet.documents[meta.document_sha256], details, "passage");
        text.tabIndex = 0;
      }
    });
  }
  const form = element("section", undefined, root);
  element("h2", "Requirement decisions", form);
  if (item.opinions) {
    const box = element("div", undefined, form, "opinions");
    element("h3", "Independent reviewer decisions", box);
    for (const [i, opinion] of item.opinions.entries()) {
      element("h4", "Reviewer " + (i === 0 ? "A" : "B") + " — " + joint[opinion.label], box);
      element("p", opinion.evidence, box);
      const list = element("ol", undefined, box);
      for (const mark of opinion.requirements) {
        const detail = [requirementLabels[mark.label], mark.evidence, mark.scope].filter(Boolean).join(" — ");
        element("li", detail, list);
      }
    }
  }
  function update() { answers.set(item.id, vote); persist(); }
  for (const [i, text] of item.requirements.entries()) {
    const group = element("fieldset", undefined, form);
    element("legend", (i + 1) + ". " + text, group);
    const mark = vote.requirements[i];
    const choice = select(requirementLabels, mark.label);
    labelControl(group, "Requirement verdict", choice);
    choice.addEventListener("change", () => { mark.label = choice.value; update(); });
    const evidence = element("textarea");
    evidence.value = mark.evidence;
    labelControl(group, "Evidence or interpretation", evidence);
    evidence.addEventListener("input", () => { mark.evidence = evidence.value; update(); });
    const scope = element("input");
    scope.value = mark.scope || "";
    labelControl(group, "Scope tags, if applicable (separate with commas)", scope);
    scope.addEventListener("input", () => { mark.scope = scope.value; update(); });
  }
  const choice = select(joint, vote.label);
  labelControl(form, "Overall verdict", choice);
  choice.addEventListener("change", () => { vote.label = choice.value; update(); });
  const rationale = element("textarea");
  rationale.value = vote.evidence;
  labelControl(form, packet.role === "adjudicator" ? "Resolution and rationale" : "Joint verdict rationale", rationale);
  rationale.addEventListener("input", () => { vote.evidence = rationale.value; update(); });
  refresh();
}
function download(data, suffix) {
  const blob = new Blob([JSON.stringify(data, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url; link.download = "synapseir-" + packet.role.toLowerCase() + "-" + suffix + ".json";
  document.body.append(link); link.click(); link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
$("role").textContent = packet.role === "adjudicator" ? "Adjudication" : "Independent reviewer " + packet.role;
$("confirm-label").hidden = packet.role !== "adjudicator";
for (const i of packet.items.keys()) $("pick").append(new Option(String(i + 1), String(i)));
$("pick").addEventListener("change", () => { index = Number($("pick").value); render(); });
$("prev").addEventListener("click", () => { index -= 1; render(); });
$("next").addEventListener("click", () => { index += 1; render(); });
$("reviewer").addEventListener("input", persist);
$("confirmed").addEventListener("change", persist);
$("draft").addEventListener("click", () => download(exportData(), "draft"));
$("export").addEventListener("click", () => {
  const data = exportData();
  if (!data.reviewer) return status("Enter your reviewer ID.");
  if (packet.role === "adjudicator" && !data.confirmed) return status("Confirm the agreements and resolutions.");
  const first = packet.items.findIndex(item => !ready(answers.get(item.id), item));
  if (first >= 0) { index = first; render(); return status("Complete the next unresolved or inconsistent decision."); }
  download(data, "complete"); status("Review exported. Send the complete JSON to the coordinator.");
});
$("import").addEventListener("change", async () => {
  const file = $("import").files[0];
  if (!file) return;
  try { restore(JSON.parse(await file.text())); render(); persist(); status("Draft restored."); }
  catch (error) { status(error.message); }
  $("import").value = "";
});
try { const saved = localStorage.getItem(storage); if (saved) restore(JSON.parse(saved)); }
catch { status("A browser draft could not be restored. Use a saved draft file."); }
render();
