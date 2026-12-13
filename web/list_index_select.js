import { app } from "../../../scripts/app.js";

const NODE_ID = "PickFromListMulti";

function connectedInputCount(node) {
  const links = app.graph.links || {};
  const slots = new Set();
  for (const id in links) {
    const l = links[id];
    if (!l) continue;
    const tid = l.target_id ?? l.targetId;
    if (tid !== node.id) continue;
    const slot = l.target_slot ?? l.targetSlot;
    const input = node.inputs?.[slot];
    if (!input || input.name === "index") continue;
    slots.add(slot);
  }
  if (slots.size > 0) return slots.size;

  // Legacy LiteGraph fallback (input.links array)
  let n = 0;
  for (const input of node.inputs) {
    if (input.name === "index") continue;
    if (input.links && input.links.length > 0) n++;
  }
  return n;
}

function syncOutputs(node) {
  const before = node.outputs.length;
  const want = Math.max(connectedInputCount(node), 1);
  while (node.outputs.length > want) node.removeOutput(node.outputs.length - 1);
  while (node.outputs.length < want) node.addOutput(`out${node.outputs.length}`, "*");
  if (before !== node.outputs.length) {
    console.log("[pick-multi] node", node.id, "outputs", before, "->", node.outputs.length);
  }
  node.setDirtyCanvas(true, true);
}

function syncAllPickNodes() {
  for (const node of app.graph._nodes) {
    if (node.comfyClass === NODE_ID || node.type === NODE_ID) {
      initNode(node);
    }
  }
}

// Echtzeit-Hooks: In diesem Frontend feuern onConnectionsChange/nodeCreated
// auf geladene Nodes nicht zuverlaessig. Jede Link-Aenderung laeuft jedoch
// durch die Graph-Methoden _addLink / removeLink / _removeLink.
function installGraphLinkHooks() {
  const g = app.graph;
  if (!g || g.__pickLinkHooks) return;
  g.__pickLinkHooks = true;
  for (const name of ["_addLink", "_removeLink", "removeLink"]) {
    const orig = g[name];
    if (typeof orig !== "function") continue;
    g[name] = function (...args) {
      const result = orig.apply(this, args);
      if (!g.configuringGraph) queueMicrotask(syncAllPickNodes);
      return result;
    };
  }
}

function initNode(node) {
  if (node.__pickInit) {
    node.__pickSync?.();
    return;
  }
  node.__pickInit = true;

  let syncing = false;
  const runSync = () => {
    if (syncing) return;
    syncing = true;
    try {
      syncOutputs(node);
    } finally {
      syncing = false;
    }
  };
  node.__pickSync = runSync;

  const originalOnChange = node.onConnectionsChange;
  node.onConnectionsChange = (linkType, index, connected, link) => {
    const result = originalOnChange?.call(node, linkType, index, connected, link);
    if (linkType === 0) runSync();
    return result;
  };

  runSync();
}

app.registerExtension({
  name: "own.pickFromListMulti.dynamicOutputs",
  nodeCreated(node) {
    if (node.comfyClass !== NODE_ID && node.type !== NODE_ID) return;
    initNode(node);
  },

  // Beim Laden eines gespeicherten Workflows koennen nodeCreated-Hooks und
  // onConnectionsChange ausbleiben -> nach dem Konfigurieren alle Nodes
  // initialisieren und neu synchronisieren.
  // (Dieses Frontend kennt 'afterConfigureGraph'; 'graphConfigured' war frueher.)
  afterConfigureGraph() {
    installGraphLinkHooks();
    for (const node of app.graph._nodes) {
      if (node.comfyClass === NODE_ID || node.type === NODE_ID) {
        initNode(node);
      }
    }
  },
  graphConfigured() {
    this.afterConfigureGraph();
  },
});
