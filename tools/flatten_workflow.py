#!/usr/bin/env python3
"""Flatten a ComfyUI UI workflow (including subgraphs) into API /prompt format.

The ComfyUI frontend does this in the browser; this does it offline so the
resulting dict can be POSTed to /prompt as-is.

    python flatten_workflow.py workflow.json [-o out.api.json] [--node-id 398]

Handles: nested subgraphs, subgraph inputs/outputs (virtual nodes -10 / -20),
widgets converted to inputs, muted nodes (mode 2/4) skipped.
"""
import argparse
import json
import sys

SUBGRAPH_IN, SUBGRAPH_OUT = -10, -20


def widget_values(node):
    """{widget_name: value} for a UI node, preferring the named mapping."""
    named = node.get("widgets_values_named")
    if named:
        return dict(named)
    out, wv = {}, node.get("widgets_values") or []
    k = 0
    for inp in node.get("inputs", []):
        if "widget" in inp and k < len(wv):
            out[inp["widget"]["name"]] = wv[k]
            k += 1
    return out


class Flattener:
    def __init__(self, ui):
        self.ui = ui
        self.subgraphs = {sg["id"]: sg for sg in ui.get("definitions", {}).get("subgraphs", [])}
        self.api = {}

    # ---- helpers -------------------------------------------------------
    @staticmethod
    def _skip(node):
        return node.get("mode", 0) in (2, 4)

    def _collect(self, container, key="id"):
        nodes = {}
        for n in container:
            nodes[n[key]] = n
        return nodes

    def emit_node(self, node, scope, prefix):
        """scope: {link_id: ref} for links visible inside this scope.
        ref is either [api_id, slot] or a literal value."""
        nid = f"{prefix}{node['id']}"
        inputs = {}
        for inp in node.get("inputs", []):
            name, link = inp.get("name"), inp.get("link")
            if link is not None:
                if link in scope:
                    inputs[name] = scope[link]
                else:
                    print(f"   unwired {node['type']}.{name} (link {link})", file=sys.stderr)
        linked = {i.get("name") for i in node.get("inputs", []) if i.get("link") in scope}
        for name, val in widget_values(node).items():
            if name not in linked:
                inputs[name] = val
        self.api[nid] = {
            "class_type": node["type"],
            "inputs": inputs,
            "_meta": {"title": node.get("title") or node["type"]},
        }
        return nid

    def expand(self, sg, prefix, subgraph_node=None, outer_links=None):
        """Expand a subgraph. Returns {output_name: [api_id, slot]}.

        outer_links: {ui_link_id: ref} from the parent scope, keyed by the link id
        attached to the *subgraph node's* input slots in the parent graph.
        """
        outer_links = outer_links or {}
        nodes = self._collect(sg["nodes"])
        links = {l["id"]: l for l in sg.get("links", [])}
        my_id = f"{prefix}sg{subgraph_node['id'] if subgraph_node else 0}_"

        # 1. create api entries for all live inner nodes
        for n in sg["nodes"]:
            if not self._skip(n):
                self.emit_node(n, {}, my_id)

        # 2. scope for inner links
        scope = {}
        for lid, l in links.items():
            src = l["origin_id"]
            if src == SUBGRAPH_IN:
                # comes from a subgraph input -> resolve in parent scope
                slot = l["origin_slot"]
                name = sg["inputs"][slot]["name"]
                ref = None
                # (a) parent had a real link into that subgraph-node input slot
                if subgraph_node is not None:
                    for pin in subgraph_node.get("inputs", []):
                        if pin.get("name") == name and pin.get("link") in outer_links:
                            ref = outer_links[pin["link"]]
                # (b) otherwise the widget default on the subgraph node
                if ref is None:
                    wv = widget_values(subgraph_node) if subgraph_node else {}
                    ref = wv.get(name, wv.get(f"value_{slot}"))
                if ref is None:
                    print(f"   subgraph {sg['name']}: no value for input '{name}'",
                          file=sys.stderr)
                    continue
                scope[lid] = ref
            elif src == SUBGRAPH_OUT:
                continue
            elif src in nodes and not self._skip(nodes[src]):
                scope[lid] = [f"{my_id}{src}", l["origin_slot"]]

        # 3. apply the scope to every inner node
        for n in sg["nodes"]:
            if self._skip(n):
                continue
            nid = f"{my_id}{n['id']}"
            inputs = {}
            for inp in n.get("inputs", []):
                link = inp.get("link")
                if link is not None and link in scope:
                    inputs[inp["name"]] = scope[link]
            linked = {i.get("name") for i in n.get("inputs", []) if i.get("link") in scope}
            for name, val in widget_values(n).items():
                if name not in linked:
                    inputs[name] = val
            self.api[nid]["inputs"] = inputs

        # 4. subgraph outputs
        outs = {}
        for slot, sg_out in enumerate(sg.get("outputs", [])):
            for lid in sg_out.get("linkIds", []):
                l = links.get(lid)
                if not l:
                    continue
                src = l["origin_id"]
                if src == SUBGRAPH_IN:  # passthrough
                    name = sg["inputs"][l["origin_slot"]]["name"]
                    if subgraph_node:
                        for pin in subgraph_node.get("inputs", []):
                            if pin.get("name") == name and pin.get("link") in outer_links:
                                outs[sg_out["name"]] = outer_links[pin["link"]]
                elif src in nodes:
                    outs[sg_out["name"]] = [f"{my_id}{src}", l["origin_slot"]]

        # 5. recurse into nested subgraph nodes
        for n in sg["nodes"]:
            if n["type"] in self.subgraphs and not self._skip(n):
                inner_scope = self.expand(self.subgraphs[n["type"]],
                                          f"{my_id}{n['id']}_", n, scope)
                # outputs of the nested subgraph feed links that originate at n
                for out_name, ref in inner_scope.items():
                    for lid, l in links.items():
                        if l["origin_id"] == n["id"] and l["origin_slot"] == 0:
                            scope.setdefault(lid, ref)
        return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workflow")
    ap.add_argument("-o", "--out")
    ap.add_argument("--node-id", type=int, help="expand only this subgraph node")
    args = ap.parse_args()

    ui = json.load(open(args.workflow))
    f = Flattener(ui)
    root_links = {}
    for l in ui.get("links", []) or []:
        l = l if isinstance(l, dict) else dict(zip(
            ("id", "origin_id", "origin_slot", "target_id", "target_slot", "type"), l))
        root_links[l["id"]] = l
    root_nodes = f._collect(ui["nodes"])
    outer_scope = {}
    for lid, l in root_links.items():
        if l["origin_id"] in root_nodes:
            outer_scope[lid] = [f"n{l['origin_id']}", l["origin_slot"]]

    # plain root nodes
    for n in ui["nodes"]:
        if n["type"] in f.subgraphs or f._skip(n):
            continue
        f.emit_node(n, outer_scope, "n")

    # subgraph nodes
    for n in ui["nodes"]:
        if n["type"] not in f.subgraphs:
            continue
        if args.node_id and n["id"] != args.node_id:
            continue
        outs = f.expand(f.subgraphs[n["type"]], "", n, outer_scope)
        # wire links that originate from this subgraph node
        for lid, l in root_links.items():
            if l["origin_id"] == n["id"]:
                ref = outs.get(list(outs)[0] if outs else None)
                if ref:
                    outer_scope[lid] = ref

    txt = json.dumps(f.api, indent=2)
    if args.out:
        open(args.out, "w").write(txt)
    else:
        print(txt)
    print(f"{len(f.api)} api nodes", file=sys.stderr)


if __name__ == "__main__":
    main()
