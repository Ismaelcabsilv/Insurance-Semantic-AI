import xml.etree.ElementTree as ET


def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    results = []

    def walk(node):
        text = (node.text or "").strip()
        if text:
            results.append({
                "tag": node.tag,
                "text": text
            })

        for child in node:
            walk(child)

    walk(root)
    return results
