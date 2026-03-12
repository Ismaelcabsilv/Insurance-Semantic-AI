from collections import defaultdict


def _attr(node, key, default=""):
    return node.get("attributes", {}).get(key, default)


def _children_map(parsed_xml):
    by_id = {}
    children = defaultdict(list)

    for node in parsed_xml:
        by_id[node["id"]] = node
        children[node["parent_id"]].append(node)

    return by_id, children


def _looks_like_oracle_forms(parsed_xml):
    has_form_module = any(node["tag"] == "FormModule" for node in parsed_xml)
    has_block_name = any(node["tag"] == "Block" and _attr(node, "Name") for node in parsed_xml)
    return has_form_module and has_block_name


def _shorten(text, max_len=2000):
    if not text:
        return ""
    if len(text) <= max_len:
        return text
    return text[:max_len] + "\n... [truncated]"


def _build_oracle_forms_documents(parsed_xml, source_file):
    by_id, children = _children_map(parsed_xml)
    documents = []

    form_module = next((n for n in parsed_xml if n["tag"] == "FormModule"), None)
    if not form_module:
        return []

    module_name = _attr(form_module, "Name")
    first_block = _attr(form_module, "FirstNavigationBlockName")
    title = _attr(form_module, "Title")
    comment = _attr(form_module, "Comment")

    blocks = [n for n in parsed_xml if n["tag"] == "Block"]
    block_names = [_attr(b, "Name") for b in blocks if _attr(b, "Name")]

    module_content = f"""
CHUNK_TYPE: module
module_name: {module_name}
title: {title}
first_navigation_block: {first_block}
total_blocks: {len(blocks)}
blocks: {", ".join(block_names)}

module_comment:
{_shorten(comment, 4000)}
""".strip()

    documents.append({
        "content": module_content,
        "metadata": {
            "chunk_type": "module",
            "source": source_file,
            "module_name": module_name,
            "first_navigation_block": first_block,
        },
    })

    for block in blocks:
        block_name = _attr(block, "Name")
        block_comment = _attr(block, "Comment")
        query_allowed = _attr(block, "QueryAllowed")
        database_block = _attr(block, "DatabaseBlock")
        query_source = _attr(block, "QueryDataSourceName")
        dml_source = _attr(block, "DMLDataName")

        direct_children = children.get(block["id"], [])
        block_items = [n for n in direct_children if n["tag"] == "Item"]
        block_triggers = [n for n in direct_children if n["tag"] == "Trigger"]

        item_names = [_attr(i, "Name") for i in block_items if _attr(i, "Name")]
        trigger_names = [_attr(t, "Name") for t in block_triggers if _attr(t, "Name")]

        block_content = f"""
CHUNK_TYPE: block
module_name: {module_name}
block_name: {block_name}
database_block: {database_block}
query_allowed: {query_allowed}
query_data_source: {query_source}
dml_data_name: {dml_source}
items_count: {len(block_items)}
triggers_count: {len(block_triggers)}
items: {", ".join(item_names)}
block_triggers: {", ".join(trigger_names)}

block_comment:
{_shorten(block_comment, 4000)}
""".strip()

        documents.append({
            "content": block_content,
            "metadata": {
                "chunk_type": "block",
                "source": source_file,
                "module_name": module_name,
                "block_name": block_name,
            },
        })

        for item in block_items:
            item_name = _attr(item, "Name")
            item_type = _attr(item, "ItemType")
            data_type = _attr(item, "DataType")
            hint = _attr(item, "Hint")
            label = _attr(item, "Label")
            canvas = _attr(item, "CanvasName")
            comment = _attr(item, "Comment")

            item_triggers = [n for n in children.get(item["id"], []) if n["tag"] == "Trigger"]
            item_trigger_names = [_attr(t, "Name") for t in item_triggers if _attr(t, "Name")]

            item_content = f"""
CHUNK_TYPE: item
module_name: {module_name}
block_name: {block_name}
item_name: {item_name}
item_type: {item_type}
data_type: {data_type}
label: {label}
hint: {hint}
canvas_name: {canvas}
item_triggers: {", ".join(item_trigger_names)}

item_comment:
{_shorten(comment, 3000)}
""".strip()

            documents.append({
                "content": item_content,
                "metadata": {
                    "chunk_type": "item",
                    "source": source_file,
                    "module_name": module_name,
                    "block_name": block_name,
                    "item_name": item_name,
                    "item_type": item_type,
                },
            })

            for trigger in item_triggers:
                trigger_name = _attr(trigger, "Name")
                trigger_text = _attr(trigger, "TriggerText")

                trigger_content = f"""
CHUNK_TYPE: trigger
module_name: {module_name}
block_name: {block_name}
owner_type: item
owner_name: {item_name}
trigger_name: {trigger_name}

trigger_text:
{_shorten(trigger_text, 12000)}
""".strip()

                documents.append({
                    "content": trigger_content,
                    "metadata": {
                        "chunk_type": "trigger",
                        "source": source_file,
                        "module_name": module_name,
                        "block_name": block_name,
                        "owner_type": "item",
                        "owner_name": item_name,
                        "trigger_name": trigger_name,
                    },
                })

        for trigger in block_triggers:
            trigger_name = _attr(trigger, "Name")
            trigger_text = _attr(trigger, "TriggerText")

            trigger_content = f"""
CHUNK_TYPE: trigger
module_name: {module_name}
block_name: {block_name}
owner_type: block
owner_name: {block_name}
trigger_name: {trigger_name}

trigger_text:
{_shorten(trigger_text, 12000)}
""".strip()

            documents.append({
                "content": trigger_content,
                "metadata": {
                    "chunk_type": "trigger",
                    "source": source_file,
                    "module_name": module_name,
                    "block_name": block_name,
                    "owner_type": "block",
                    "owner_name": block_name,
                    "trigger_name": trigger_name,
                },
            })

    return documents


def _build_generic_documents(parsed_xml, source_file):
    lines = []

    for node in parsed_xml:
        tag = node.get("tag", "")
        text = node.get("text", "")
        attrs = node.get("attributes", {})
        path = node.get("path", "")

        if text or attrs:
            lines.append(f"path: {path}")
            lines.append(f"tag: {tag}")

            if attrs:
                for k, v in attrs.items():
                    lines.append(f"attr_{k}: {v}")

            if text:
                lines.append(f"text: {text}")

            lines.append("")

    content = "\n".join(lines).strip()

    return [{
        "content": content,
        "metadata": {
            "chunk_type": "generic_xml",
            "source": source_file,
            "total_nodes": len(parsed_xml),
        },
    }]


def build_documents(parsed_xml, source_file="uploaded.xml"):
    if _looks_like_oracle_forms(parsed_xml):
        return _build_oracle_forms_documents(parsed_xml, source_file)

    return _build_generic_documents(parsed_xml, source_file)


def build_document(parsed_xml, source_file="uploaded.xml"):
    docs = build_documents(parsed_xml, source_file)
    combined = "\n\n".join(doc["content"] for doc in docs)

    return {
        "content": combined,
        "metadata": {
            "source": source_file,
            "total_chunks": len(docs),
        },
    }
