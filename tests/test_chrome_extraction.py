"""
tests/test_chrome_extraction.py - Verification of Chrome Extension Wikipedia & DOM Extraction Rules

Verifies:
1. Article container identification hierarchy (Wikipedia containers prioritized over generic).
2. Strict chrome exclusion (.mw-empty-elt, .mw-editsection, .reflist, .navbox, .infobox, .sidebar, .vector-toc, #toc, .hatnote, .noprint, #catlinks, table, .reference, figure, nav, header, footer, aside).
3. Prose quality filters (length >= 60, words >= 10, alpha words >= 8).
4. DOM token masking ([[R1X]]) and faithful HTML restoration with inline links & reference citations.
5. Chunked batching logic (chunks of 5, capped at 50 paragraphs).
"""

import html
from html.parser import HTMLParser
import json
import os
import re
import shutil
import subprocess
import unittest
from typing import Dict, List, Optional, Set


class DOMNode:
    """Lightweight DOM node representation for HTML testing."""

    def __init__(self, tag: str, attrs: Dict[str, str], parent: Optional["DOMNode"] = None):
        self.tag = tag.upper()
        self.attrs = attrs
        self.classes: Set[str] = set(attrs.get("class", "").split())
        self.node_id = attrs.get("id", "")
        self.parent = parent
        self.children: List["DOMNode"] = []
        self.text_content: str = ""

    def add_child(self, child: "DOMNode"):
        self.children.append(child)

    def get_full_text(self) -> str:
        res = [self.text_content]
        for c in self.children:
            res.append(c.get_full_text())
        return re.sub(r"\s+", " ", " ".join(res)).strip()

    def has_descendant_tag(self, tags: Set[str]) -> bool:
        for c in self.children:
            if c.tag in tags or c.has_descendant_tag(tags):
                return True
        return False

    def matches_excluded(
        self,
        excluded_classes: Set[str],
        excluded_ids: Set[str],
        excluded_tags: Set[str],
        excluded_roles: Optional[Set[str]] = None,
    ) -> bool:
        if self.tag in excluded_tags:
            return True
        if self.node_id and self.node_id in excluded_ids:
            return True
        if any(c in excluded_classes for c in self.classes):
            return True
        if "hidden" in self.attrs or self.attrs.get("aria-hidden") == "true":
            return True
        if excluded_roles and self.attrs.get("role") in excluded_roles:
            return True
        return False

    def is_inside_excluded(
        self,
        excluded_classes: Set[str],
        excluded_ids: Set[str],
        excluded_tags: Set[str],
        excluded_roles: Optional[Set[str]] = None,
    ) -> bool:
        curr = self
        while curr is not None:
            if curr.matches_excluded(excluded_classes, excluded_ids, excluded_tags, excluded_roles):
                return True
            curr = curr.parent
        return False


class SimpleHTMLDOMBuilder(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = DOMNode("ROOT", {})
        self.current = self.root

    def handle_starttag(self, tag, attrs):
        attr_dict = dict(attrs)
        node = DOMNode(tag, attr_dict, self.current)
        self.current.add_child(node)
        # Void tags don't nest
        if tag.lower() not in {"br", "img", "input", "hr", "meta", "link"}:
            self.current = node

    def handle_endtag(self, tag):
        if self.current != self.root and self.current.tag == tag.upper():
            self.current = self.current.parent

    def handle_data(self, data):
        self.current.text_content += data


EXCLUDED_CLASSES = {
    "mw-empty-elt", "mw-editsection", "reflist", "references", "mw-references-wrap",
    "navbox", "infobox", "sidebar", "vector-toc", "hatnote", "noprint", "catlinks",
    "reference", "metadata", "gallery", "gallerycaption", "thumb", "thumbcaption",
    "mwe-math-element", "mwe-math-fallback-image-inline", "math",
    "ambox", "ombox", "tmbox", "mw-jump-link", "shortdescription", "sistersitebox",
    "breadcrumb", "breadcrumbs", "comments",
}
EXCLUDED_IDS = {"toc", "catlinks", "comments"}
EXCLUDED_ROLES = {"navigation", "banner", "contentinfo", "complementary", "dialog"}
EXCLUDED_TAGS = {
    "NAV", "HEADER", "FOOTER", "ASIDE", "SCRIPT", "STYLE", "BUTTON",
    "FORM", "INPUT", "TEXTAREA", "SELECT", "NOSCRIPT", "PRE", "CODE",
    "FIGURE", "FIGCAPTION", "TABLE", "THEAD", "TBODY", "TFOOT", "TR", "TH", "TD"
}


def mask_dom_content(node: DOMNode) -> tuple[str, dict[str, str]]:
    """
    Python equivalent of content.js maskElementContent.
    Masks atomic elements (a, sup, sub, code, .reference, .mwe-math-element) and short styling tags,
    while recursively traversing phrasing/wrapper containers (span, etc.) to ensure all prose is preserved.
    """
    token_map = {}
    token_idx = 1

    atomic_tags = {"A", "SUP", "SUB", "CODE", "KBD", "VAR", "SAMP", "IMG", "SVG"}

    def reconstruct_outer(n: DOMNode) -> str:
        attrs = " ".join(f'{k}="{v}"' for k, v in n.attrs.items())
        attr_part = f" {attrs}" if attrs else ""
        inner = n.text_content
        for ch in n.children:
            inner += reconstruct_outer(ch)
        return f"<{n.tag.lower()}{attr_part}>{inner}</{n.tag.lower()}>"

    def process_node(n: DOMNode) -> str:
        nonlocal token_idx
        # Strip inline editsection or noprint
        if "mw-editsection" in n.classes or "noprint" in n.classes:
            return ""

        is_atomic = (
            n.tag in atomic_tags
            or "reference" in n.classes
            or "mwe-math-element" in n.classes
        )

        words = n.get_full_text().split()
        is_short_styling = (
            n.tag in {"B", "STRONG", "I", "EM", "MARK", "ABBR", "CITE"}
            and len(words) <= 5
            and len(n.get_full_text()) < 50
        )

        if is_atomic or is_short_styling:
            token = f"[[R{token_idx}X]]"
            token_idx += 1
            token_map[token] = reconstruct_outer(n)
            return token

        # Transparent wrapper (e.g. SPAN, DIV, or long phrasing)
        res = [n.text_content]
        for child in n.children:
            res.append(process_node(child))
        return " ".join(r for r in res if r)

    masked_parts = [node.text_content]
    for child in node.children:
        masked_parts.append(process_node(child))

    clean_masked = " ".join(p for p in masked_parts if p).strip()
    clean_masked = re.sub(r"\s+", " ", clean_masked)
    return clean_masked, token_map


def scan_prose_nodes(root_node: DOMNode) -> List[DOMNode]:
    """Applies extraction rules from content.js."""
    candidates = []

    def collect(node: DOMNode):
        if node.tag in {"P", "LI", "BLOCKQUOTE"}:
            candidates.append(node)
        for child in node.children:
            collect(child)

    collect(root_node)

    eligible = []
    for node in candidates:
        # Exclude nested paragraph/blockquote/list-item containers
        if node.has_descendant_tag({"P", "BLOCKQUOTE", "LI"}):
            continue

        # Exclude chrome or inside chrome
        if node.is_inside_excluded(EXCLUDED_CLASSES, EXCLUDED_IDS, EXCLUDED_TAGS, EXCLUDED_ROLES):
            continue

        raw = node.get_full_text()
        words = raw.split()
        alpha_words = [w for w in words if re.search(r"[a-zA-Z]", w)]

        # Prose quality filter: >= 60 chars, >= 10 words, >= 8 alpha words
        if len(raw) < 60 or len(words) < 10 or len(alpha_words) < 8:
            continue

        # Reject link-heavy / token-heavy nodes with negligible unmasked prose
        masked_text, _ = mask_dom_content(node)
        unmasked_prose = re.sub(r"\[\[R\d+X\]\]", " ", masked_text)
        unmasked_prose = re.sub(r"\s+", " ", unmasked_prose).strip()
        unmasked_alpha_words = [w for w in unmasked_prose.split() if re.search(r"[a-zA-Z]", w)]
        if len(unmasked_prose) < 25 or len(unmasked_alpha_words) < 5:
            continue

        eligible.append(node)

    return eligible


def chunk_batch(items: list, chunk_size: int = 5, max_items: int = 50) -> list[list]:
    capped = items[:max_items]
    return [capped[i:i + chunk_size] for i in range(0, len(capped), chunk_size)]


class TestChromeExtensionExtraction(unittest.TestCase):
    """Test suite for Chrome Extension Wikipedia & DOM extraction profiling."""

    def setUp(self):
        self.sample_wikipedia_html = """
        <div id="bodyContent">
          <div id="mw-content-text">
            <div class="mw-parser-output">
              <h1>Solar Photovoltaics</h1>
              <div class="hatnote">For other solar energy technologies, see Solar power.</div>
              <div class="mw-empty-elt"></div>
              <table class="infobox">
                <tr><td>Photovoltaics Overview</td></tr>
                <tr><td><p>Direct conversion of light into electricity.</p></td></tr>
              </table>
              <div id="toc" class="vector-toc">
                <ul><li>Overview</li><li>History</li></ul>
              </div>

              <!-- Valid Prose Paragraph 1 -->
              <p id="p1">
                Photovoltaic solar energy systems utilize substantial semiconductor assemblies in order to facilitate the
                direct conversion of incident solar radiation into electrical current; subsequently, the methodology demonstrates
                exponential technological expansion across modern electrical generation facilities.
              </p>

              <!-- Edit Section Chrome inside heading -->
              <h2>History <span class="mw-editsection">[edit]</span></h2>

              <!-- Short caption to filter out (< 60 chars or < 10 words) -->
              <p id="caption1">Coordinates: 40°42′46″N 74°00′21″W. Figure 1: Bandgap.</p>

              <!-- Valid Prose Paragraph 2 with citation and links -->
              <p id="p2">
                Although manufacturing corporations formulated numerous experimental chemical processes in order to ascertain
                photovoltaic conversion efficiency, early crystalline prototypes demonstrated insufficient thermodynamic endurance during
                extended thermal cycling in leading laboratory installations.
              </p>

              <!-- Valid Prose Paragraph 3 with transparent span wrapper -->
              <p id="p_span">
                <span class="article-lead">Solar energy generation requires comprehensive evaluation of meteorological conditions in order to ascertain whether photovoltaic installations maintain consistent electrical generation across seasonal fluctuations.</span>
              </p>

              <!-- Math formula element to filter out -->
              <div class="mwe-math-element">
                <span class="math">E = mc^2</span>
              </div>

              <!-- MediaWiki article warning box to filter out -->
              <div class="ambox">
                <p>This article contains claims that need independent verification.</p>
              </div>

              <!-- MediaWiki TOC with class="toc" to filter out -->
              <div class="toc">
                <ul><li>Navigation section</li></ul>
              </div>

              <!-- Reference List (reflist) to filter out -->
              <div class="reflist">
                <ol>
                  <li class="reference">Becquerel, E. (1839). Research on electric effects in solar radiation.</li>
                  <li class="reference">NREL (2024). Best Research-Cell Efficiencies chart and data.</li>
                </ol>
              </div>

              <!-- MediaWiki plain references wrap without .reflist to filter out -->
              <div class="mw-references-wrap">
                <ol class="references">
                  <li id="cite4">Green, M. A. (2023). Solar cell efficiency tables. Progress in Photovoltaics, 31(7), 651-663.</li>
                </ol>
              </div>

              <!-- Navbox to filter out -->
              <table class="navbox">
                <tr><td>Renewable Energy: Solar, Wind, Hydro, Geothermal, Biomass</td></tr>
              </table>

              <!-- Catlinks to filter out -->
              <div id="catlinks">Categories: Solar power | Renewable energy</div>
            </div>
          </div>
        </div>
        """

    def test_wikipedia_chrome_filtering(self):
        """Wikipedia chrome elements (.hatnote, .infobox, .vector-toc, .toc, .reflist, .references, .mwe-math-element, .ambox, .navbox, #catlinks) are 100% excluded."""
        parser = SimpleHTMLDOMBuilder()
        parser.feed(self.sample_wikipedia_html)
        eligible = scan_prose_nodes(parser.root)

        # Only p1, p2, and p_span should be eligible
        eligible_ids = [n.node_id for n in eligible]
        self.assertEqual(eligible_ids, ["p1", "p2", "p_span"], f"Expected ['p1', 'p2', 'p_span'] but got {eligible_ids}")

    def test_prose_quality_filters_out_short_formula_and_captions(self):
        """Prose quality filters reject short captions, datelines, and coordinate snippets."""
        short_snippets = [
          "<p>Coordinates: 51°30′N 0°07′W</p>",
          "<p>Figure 1: Silicon wafer assembly diagram.</p>",
          "<p>Main article: History of science</p>",
          "<p>See also: Solar thermal energy and Wind turbines</p>",
        ]
        for snippet in short_snippets:
            parser = SimpleHTMLDOMBuilder()
            parser.feed(snippet)
            eligible = scan_prose_nodes(parser.root)
            self.assertEqual(len(eligible), 0, f"Expected '{snippet}' to be filtered out, but it was accepted.")

    def test_prose_quality_accepts_rich_paragraphs(self):
        """Prose quality filter accepts complex prose with >= 60 characters and >= 10 words."""
        valid_prose = """
        <p id="rich1">
          The international research consortium completed an exhaustive investigation in order to ascertain
          whether decentralized electrical generation improves network reliability across rural municipal districts.
        </p>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(valid_prose)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual(len(eligible), 1)
        self.assertEqual(eligible[0].node_id, "rich1")

    def test_dom_token_masking_and_restoration(self):
        """DOM token masking ([[R1X]]) preserves inline links and reference tags faithfully."""
        text_with_elements = (
            'Engineers examine whether [[R1X]] and [[R2X]] can maintain stability.'
        )
        token_map = {
            "[[R1X]]": '<a href="https://example.com/consensus">Byzantine fault tolerance</a>',
            "[[R2X]]": '<sup class="reference"><a href="#cite1">[1]</a></sup>',
        }

        # Simulate simplified output that keeps tokens intact
        simplified_output = (
            'Engineers test whether [[R1X]] and [[R2X]] can keep systems stable.'
        )

        restored = simplified_output
        for tok, outer_html in token_map.items():
            restored = restored.replace(tok, outer_html)

        self.assertIn('<a href="https://example.com/consensus">Byzantine fault tolerance</a>', restored)
        self.assertIn('<sup class="reference"><a href="#cite1">[1]</a></sup>', restored)
        self.assertNotIn("[[R1X]]", restored)
        self.assertNotIn("[[R2X]]", restored)

    def test_dom_token_masking_with_transparent_span_and_atomic_tags(self):
        """DOM token masking traverses transparent spans to preserve prose, while turning leaf atomic elements into tokens."""
        raw_html = (
            '<p id="sample">'
            '<span class="article-lead">'
            'Engineers examine whether <a href="https://example.com/consensus">Byzantine fault tolerance</a> '
            'and <strong>quorum mechanisms</strong> can maintain operational stability.'
            '<sup class="reference"><a href="#cite1">[1]</a></sup>'
            '</span>'
            '</p>'
        )
        parser = SimpleHTMLDOMBuilder()
        parser.feed(raw_html)
        p_node = parser.root.children[0]

        masked_text, token_map = mask_dom_content(p_node)

        # The prose inside span must NOT be replaced with a single [[R1X]] token
        self.assertIn("Engineers examine whether", masked_text)
        self.assertIn("can maintain operational stability.", masked_text)

        # The atomic tags must be masked
        self.assertIn("[[R1X]]", masked_text)
        self.assertIn("[[R2X]]", masked_text)
        self.assertIn("[[R3X]]", masked_text)

        # Reconstructed outerHTML of atomic tags should match
        self.assertIn('<a href="https://example.com/consensus">Byzantine fault tolerance</a>', token_map["[[R1X]]"])
        self.assertIn('<strong>quorum mechanisms</strong>', token_map["[[R2X]]"])
        self.assertIn('reference', token_map["[[R3X]]"])

        # Restoring tokens should produce the complete HTML
        restored = masked_text
        for tok, outer_html in token_map.items():
            restored = restored.replace(tok, outer_html)

        self.assertIn('<a href="https://example.com/consensus">Byzantine fault tolerance</a>', restored)
        self.assertIn('<strong>quorum mechanisms</strong>', restored)
        self.assertNotIn("[[R1X]]", restored)

    def test_plain_references_without_reflist_filtered_out(self):
        """MediaWiki references lists using plain ol.references without .reflist are strictly excluded."""
        html_snippet = """
        <div>
          <div class="mw-references-wrap">
            <ol class="references">
              <li id="cite1">Smith, J. (2023). Empirical analysis of photovoltaic materials and semiconductors in modern energy systems.</li>
            </ol>
          </div>
        </div>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(html_snippet)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual(len(eligible), 0, "Expected plain ol.references to be filtered out, but it was accepted.")

    def test_math_formula_elements_filtered_out(self):
        """Wikipedia .mwe-math-element formula blocks are strictly excluded."""
        html_snippet = r"""
        <div>
          <div class="mwe-math-element">
            <p>{\displaystyle {\begin{aligned}E&=mc^{2}\\\Delta p\Delta x&\geq {\frac {\hbar }{2}}\end{aligned}}}</p>
          </div>
        </div>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(html_snippet)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual(len(eligible), 0, "Expected .mwe-math-element to be filtered out, but it was accepted.")

    def test_chunked_batching_splits_and_caps(self):
        """Chunked batching splits paragraphs into chunks of 5 and caps maximum at 50."""
        # Create 120 mock paragraph items
        items = [f"Paragraph {i}" for i in range(120)]
        chunks = chunk_batch(items, chunk_size=5, max_items=50)

        # Total capped items should be 50 -> 10 chunks of 5
        self.assertEqual(len(chunks), 10)
        total_items_in_chunks = sum(len(c) for c in chunks)
        self.assertEqual(total_items_in_chunks, 50)
        self.assertEqual(chunks[0], ["Paragraph 0", "Paragraph 1", "Paragraph 2", "Paragraph 3", "Paragraph 4"])
        self.assertEqual(chunks[-1], ["Paragraph 45", "Paragraph 46", "Paragraph 47", "Paragraph 48", "Paragraph 49"])

    def test_chunked_batching_small_page(self):
        """Chunked batching correctly handles smaller pages (e.g., 7 paragraphs -> chunks of 5 and 2)."""
        items = [f"Paragraph {i}" for i in range(7)]
        chunks = chunk_batch(items, chunk_size=5, max_items=50)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(len(chunks[0]), 5)
        self.assertEqual(len(chunks[1]), 2)

    def test_extension_inline_word_diff_and_sensitivity_assets(self):
        """Verify extension CSS, HTML, and JS contain inline diff highlighting and sensitivity selector."""
        import os
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_dir = os.path.join(base_dir, "chrome-extension")

        # 1. content.css has #0d9488 and readable-word-diff mark
        css_path = os.path.join(ext_dir, "content.css")
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        self.assertIn("#0d9488", css_content)
        self.assertIn("mark.readable-word-diff", css_content)
        self.assertIn("border-left: 3px solid #0d9488", css_content)

        # 2. popup.html removes sensitivity-select/speed-select and exposes Tesla-style level-profile-panel
        html_path = os.path.join(ext_dir, "popup.html")
        with open(html_path, "r", encoding="utf-8") as f:
            html_content = f.read()
        self.assertNotIn('id="sensitivity-select"', html_content)
        self.assertNotIn('id="speed-select"', html_content)
        self.assertIn('id="level-profile-panel"', html_content)
        self.assertIn('data-tier="light"', html_content)
        self.assertIn('data-tier="standard"', html_content)
        self.assertIn('data-tier="ultra_easy"', html_content)

        # 3. popup.js handles SIMPLIFICATION_TIERS, readable_tier, and readable_sensitivity
        js_path = os.path.join(ext_dir, "popup.js")
        with open(js_path, "r", encoding="utf-8") as f:
            js_content = f.read()
        self.assertIn("SIMPLIFICATION_TIERS", js_content)
        self.assertIn("readable_tier", js_content)
        self.assertIn("readable_sensitivity", js_content)
        self.assertIn('LOCKED_SPEED = "fast"', js_content)

        # 4. content.js contains buildInlineDiffHtml and readable-word-diff
        content_js_path = os.path.join(ext_dir, "content.js")
        with open(content_js_path, "r", encoding="utf-8") as f:
            cjs_content = f.read()
        self.assertIn("buildInlineDiffHtml", cjs_content)
        self.assertIn("readable-word-diff", cjs_content)
        self.assertIn("sensitivity", cjs_content)
        # Ensure brackets are NOT excluded from tokenization regex
        self.assertNotIn(r"[^\s\w\[\]]+", cjs_content)
        # Ensure regex.lastIndex = 0 is present for state reset
        self.assertIn("regex.lastIndex = 0", cjs_content)

        # 5. content.css contains span.readable-page-changed rule
        self.assertIn("span.readable-page-changed", css_content)
        self.assertIn("border-left: none", css_content)

    def test_diff_tokenization_preserves_brackets_and_citations(self):
        """Simulate content.js tokenization regex and confirm brackets [1] are not stripped."""
        pattern = re.compile(r"(\[\[R\d+X\]\]|[a-zA-Z0-9_\u00C0-\u024F]+(?:['\u2019-][a-zA-Z0-9_\u00C0-\u024F]+)*|\s+|[^\s\w]+)")
        sample_text = "The study conducted in [1990] proved the hypothesis [1] with [[R1X]] references."
        tokens = pattern.findall(sample_text)
        reconstructed = "".join(tokens)
        self.assertEqual(reconstructed, sample_text, "Tokenization must faithfully preserve all brackets and punctuation.")
        self.assertIn("[1990]", reconstructed)
        self.assertIn("[1]", reconstructed)
        self.assertIn("[[R1X]]", tokens)

    def test_mask_dom_content_collapses_multiline_whitespace(self):
        """mask_dom_content collapses multi-line HTML indentation to single spaces while keeping atomic code intact."""
        raw_html = (
            '<p id="ws1">\n'
            '    Photovoltaic systems   utilize\n'
            '    semiconductor   assemblies with <a href="#a">silicon\n'
            '    wafers</a> and <code>inline_fn(x)</code> across modern power facilities.\n'
            '</p>'
        )
        parser = SimpleHTMLDOMBuilder()
        parser.feed(raw_html)
        p_node = parser.root.children[0]
        masked, token_map = mask_dom_content(p_node)

        self.assertNotIn("\n", masked)
        self.assertNotIn("  ", masked)
        self.assertIn("Photovoltaic systems utilize semiconductor assemblies with", masked)
        self.assertIn("[[R1X]]", masked)
        self.assertIn("[[R2X]]", masked)
        self.assertIn("across modern power facilities.", masked)
        self.assertIn("<code>inline_fn(x)</code>", token_map["[[R2X]]"])

    def test_expanded_chrome_aria_hidden_breadcrumbs_comments_excluded(self):
        """[hidden], ARIA roles, .breadcrumb/.breadcrumbs, and #comments/.comments are excluded."""
        html_snippet = """
        <div>
          <div hidden><p id="hidden_p">This hidden paragraph contains sufficient prose length and word count to pass quality checks otherwise.</p></div>
          <div role="navigation"><p id="nav_p">Navigation prose paragraph with more than ten words and over sixty characters total.</p></div>
          <div role="banner"><p id="banner_p">Banner announcement paragraph with more than ten words and over sixty characters total.</p></div>
          <div role="contentinfo"><p id="contentinfo_p">Contentinfo footer paragraph with more than ten words and over sixty characters total.</p></div>
          <div role="complementary"><p id="comp_p">Complementary sidebar paragraph with more than ten words and over sixty characters total.</p></div>
          <div role="dialog"><p id="dialog_p">Dialog modal paragraph with more than ten words and over sixty characters total.</p></div>
          <div class="breadcrumbs"><p id="bc_p">Home / Science / Physics / Renewable Energy / Solar Photovoltaic Systems</p></div>
          <div id="comments"><p id="comment_p">User comment expressing opinions with sufficient words and over sixty characters in length.</p></div>
          <p id="valid_p">Engineers systematically evaluate whether distributed generation protocols sustain grid frequency stability during peak load intervals.</p>
        </div>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(html_snippet)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual([n.node_id for n in eligible], ["valid_p"])

    def test_nested_list_items_skipped_while_inner_kept(self):
        """Outer <li> containing nested <li> is skipped so inner eligible <li> is processed without duplication."""
        html_snippet = """
        <ul>
          <li id="outer_li">
            Overview of distributed consensus mechanisms across fault-tolerant cluster networks:
            <ul>
              <li id="inner_li">Byzantine fault tolerance protocols require quorum intersection across independent validator nodes to preserve safety.</li>
            </ul>
          </li>
        </ul>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(html_snippet)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual([n.node_id for n in eligible], ["inner_li"])

    def test_link_heavy_paragraph_and_list_item_rejected(self):
        """Link-heavy <p>/<li> nodes with negligible unmasked prose (<25 chars or <5 alpha words) are rejected."""
        html_snippet = """
        <div>
          <p id="link_p">See also: <a href="#1">Photovoltaics</a>, <a href="#2">Solar thermal energy</a>, <a href="#3">Grid parity</a>, <a href="#4">Net metering</a>.</p>
          <li id="link_li">Related topics: <a href="#a">Semiconductor physics</a> and <a href="#b">Renewable electricity generation</a>.</li>
          <p id="real_p">Photovoltaic arrays convert incident solar radiation directly into electrical energy using <a href="#c">silicon cells</a>.</p>
        </div>
        """
        parser = SimpleHTMLDOMBuilder()
        parser.feed(html_snippet)
        eligible = scan_prose_nodes(parser.root)
        self.assertEqual([n.node_id for n in eligible], ["real_p"])

    def test_extension_llm_primary_defaults_and_ui_assets(self):
        """Verify llm is primary selected default and error/visibility/pacing invariants exist across M2 assets."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_dir = os.path.join(base_dir, "chrome-extension")

        with open(os.path.join(ext_dir, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        mode_block = re.search(r'<select id="mode-select".*?</select>', popup_html, re.S)
        self.assertIsNotNone(mode_block)
        first_mode_opt = re.search(r'<option\s+[^>]*>', mode_block.group(0))
        self.assertIsNotNone(first_mode_opt)
        self.assertIn('value="llm"', first_mode_opt.group(0))
        self.assertIn("selected", first_mode_opt.group(0))

        scratch_block = re.search(r'<select id="scratchpad-mode-select".*?</select>', popup_html, re.S)
        self.assertIsNotNone(scratch_block)
        first_scratch_opt = re.search(r'<option\s+[^>]*>', scratch_block.group(0))
        self.assertIsNotNone(first_scratch_opt)
        self.assertIn('value="llm"', first_scratch_opt.group(0))
        self.assertIn("selected", first_scratch_opt.group(0))
        self.assertIn('id="stat-engine-badge" class="engine-badge hidden">AI (LLM)<', popup_html)

        with open(os.path.join(ext_dir, "popup.css"), "r", encoding="utf-8") as f:
            popup_css = f.read()
        for cls in [".status-container span", ".status-error", ".status-warning", ".engine-badge-warning", ".chip-warning"]:
            self.assertIn(cls, popup_css)

        with open(os.path.join(ext_dir, "popup.js"), "r", encoding="utf-8") as f:
            popup_js = f.read()
        self.assertIn('VALID_MODES = new Set(["llm", "hybrid", "rules"])', popup_js)
        self.assertIn('llm: "AI (LLM)"', popup_js)
        self.assertIn("parseHttpErrorDetail", popup_js)
        self.assertIn("response.error", popup_js)

        with open(os.path.join(ext_dir, "content.js"), "r", encoding="utf-8") as f:
            content_js = f.read()
        self.assertIn('mode: "llm"', content_js)
        self.assertIn('options.mode || "llm"', content_js)
        self.assertIn('let preferredMode = "llm"', content_js)
        self.assertIn("isVisibleElement", content_js)
        self.assertIn("getComputedStyle", content_js)
        self.assertIn("parseApiErrorDetail", content_js)
        self.assertIn('querySelector("p, blockquote, li")', content_js)
        self.assertIn('maskedText.replace(/\\s+/g, " ").trim()', content_js)
        self.assertIn('mode === "llm" ? 200 : 40', content_js)

        with open(os.path.join(ext_dir, "test-page.html"), "r", encoding="utf-8") as f:
            test_page_html = f.read()
        self.assertIn('id="tb-simplify-llm"', test_page_html)
        self.assertIn('id="tb-sensitivity"', test_page_html)
        self.assertIn("isVisibleElement", test_page_html)
        self.assertIn("parseHarnessErrorDetail", test_page_html)
        self.assertIn('sensitivity: sensitivity', test_page_html)

    def test_content_js_behavioral_extraction_and_error_surfacing(self):
        """Execute content.js under a Node mocked DOM/fetch harness to verify extraction, defaults, abort, and fallback surfacing."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        content_js_path = os.path.join(base_dir, "chrome-extension", "content.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const contentJsCode = fs.readFileSync(process.argv[1], "utf8");

function makeNode(tag, opts = {}) {
  const attrs = Object.assign({}, opts.attrs || {});
  if (opts.id) attrs.id = opts.id;
  if (opts.className) attrs.class = opts.className;
  const classSet = new Set((attrs.class || "").split(/\s+/).filter(Boolean));
  const style = Object.assign({ display: "block", visibility: "visible", opacity: "1" }, opts.style || {});

  const node = {
    nodeType: opts.nodeType || 1,
    tagName: (tag || "DIV").toUpperCase(),
    id: attrs.id || "",
    attrs,
    style,
    parentElement: null,
    parentNode: null,
    childNodes: [],
    offsetParent: opts.hiddenLayout ? null : {},
    offsetWidth: opts.hiddenLayout ? 0 : 400,
    offsetHeight: opts.hiddenLayout ? 0 : 40,
    isContentEditable: false,
    _text: opts.text || "",
    _innerHtml: opts.innerHTML || "",
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this._text + this.childNodes.map((c) => c.textContent).join("");
    },
    set textContent(v) {
      this._text = String(v);
      this.childNodes = [];
    },
    get innerText() {
      if (this.style.display === "none") return "";
      return this.textContent;
    },
    get innerHTML() {
      return this._innerHtml || this.textContent;
    },
    set innerHTML(v) {
      this._innerHtml = String(v);
    },
    get className() {
      return Array.from(classSet).join(" ");
    },
    set className(v) {
      classSet.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach((c) => classSet.add(c));
      attrs.class = Array.from(classSet).join(" ");
    },
    get outerHTML() {
      const attrStr = Object.entries(this.attrs).map(([k, v]) => `${k}="${v}"`).join(" ");
      const open = attrStr ? `<${this.tagName.toLowerCase()} ${attrStr}>` : `<${this.tagName.toLowerCase()}>`;
      return `${open}${this.innerHTML}</${this.tagName.toLowerCase()}>`;
    },
    hasAttribute(name) {
      return Object.prototype.hasOwnProperty.call(this.attrs, name);
    },
    getAttribute(name) {
      return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null;
    },
    setAttribute(name, val) {
      this.attrs[name] = String(val);
    },
    removeAttribute(name) {
      delete this.attrs[name];
    },
    classList: {
      add: (...cls) => cls.forEach((c) => classSet.add(c)),
      remove: (...cls) => cls.forEach((c) => classSet.delete(c)),
      contains: (c) => classSet.has(c),
    },
    matches(selectorList) {
      if (!selectorList) return false;
      return selectorList.split(",").map((s) => s.trim()).some((sel) => {
        if (!sel) return false;
        if (sel === "[hidden]") return node.hasAttribute("hidden");
        const attrMatch = sel.match(/^\[([a-zA-Z0-9_-]+)='([^']+)'\]$/);
        if (attrMatch) return node.getAttribute(attrMatch[1]) === attrMatch[2];
        if (sel.startsWith(".")) return classSet.has(sel.slice(1));
        if (sel.startsWith("#")) return node.id === sel.slice(1);
        if (sel.includes(">")) {
          const parts = sel.split(">").map((p) => p.trim());
          return parts.length === 2 && node.matches(parts[1]) && node.parentElement && node.parentElement.matches(parts[0]);
        }
        return node.tagName === sel.toUpperCase();
      });
    },
    closest(selectorList) {
      let cur = this;
      while (cur) {
        if (cur.matches && cur.matches(selectorList)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
    querySelectorAll(selectorList) {
      const out = [];
      const walk = (cur) => {
        for (const ch of cur.childNodes) {
          if (ch.nodeType === 1) {
            if (ch.matches(selectorList)) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(this);
      return out;
    },
    querySelector(selectorList) {
      return this.querySelectorAll(selectorList)[0] || null;
    },
    appendChild(child) {
      child.parentElement = this;
      child.parentNode = this;
      this.childNodes.push(child);
      return child;
    },
    remove() {
      if (this.parentElement) {
        this.parentElement.childNodes = this.parentElement.childNodes.filter((c) => c !== this);
      }
    },
    contains(other) {
      let cur = other;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentElement;
      }
      return false;
    },
  };
  return node;
}

function makeText(text) {
  return makeNode("#TEXT", { nodeType: 3, text });
}

function makeProseP(id, text, extraChildren = []) {
  const p = makeNode("p", { id });
  p.appendChild(makeText(text));
  extraChildren.forEach((ch) => p.appendChild(ch));
  return p;
}

function createHarness(fetchImpl, opts = {}) {
  const body = makeNode("body");
  const listeners = [];
  const progressMessages = [];
  const fetchCalls = [];

  const doc = {
    body,
    contains: (el) => body.contains(el),
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    querySelector: (sel) => body.querySelector(sel),
    getElementById: (id) => body.querySelector(`#${id}`),
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => makeText(t),
    addEventListener: () => {},
  };

  const sandbox = {
    window: {
      __readableInitialized: false,
      innerWidth: 1280,
      scrollX: 0,
      scrollY: 0,
      getComputedStyle: (el) => el.style || { display: "block", visibility: "visible", opacity: "1" },
      getSelection: () => ({ rangeCount: 0, isCollapsed: true, toString: () => "" }),
    },
    Node: { TEXT_NODE: 3, ELEMENT_NODE: 1 },
    document: doc,
    chrome: {
      storage: {
        local: {
          get: async () => (opts.storage || {}),
        },
      },
      runtime: {
        onMessage: { addListener: (fn) => listeners.push(fn) },
        sendMessage: (msg) => {
          progressMessages.push(msg);
          return Promise.resolve();
        },
      },
    },
    fetch: async (url, init) => {
      fetchCalls.push({ url, body: JSON.parse(init.body) });
      return fetchImpl(url, JSON.parse(init.body), fetchCalls.length);
    },
    console: { warn: () => {}, error: () => {}, debug: () => {}, log: () => {} },
    setTimeout,
    clearTimeout,
    Promise,
    Set,
    Map,
    Uint16Array,
    Array,
    Error,
    parseFloat,
    JSON,
    String,
    Math,
  };
  sandbox.window.window = sandbox.window;
  vm.runInNewContext(contentJsCode, sandbox);

  const sendAction = (msg) =>
    new Promise((resolve) => {
      const maybeAsync = listeners[0](msg, {}, resolve);
      if (!maybeAsync) {
        // sync response already invoked resolve
      }
    });

  return { body, sendAction, progressMessages, fetchCalls, doc };
}

(async () => {
  // Test 1: Hidden wiki container skipped, largest visible <article> chosen, nested <li> + link-only + whitespace normalized
  const h1 = createHarness(async (_url, body) => ({
    ok: true,
    status: 200,
    json: async () => ({
      results: body.texts.map((t) => ({
        original: t,
        simplified_text: t.replace("substantial", "large"),
        changed: t.includes("substantial"),
        selected_engine: "llm",
        fallback_used: false,
      })),
    }),
  }));

  const hiddenWiki = makeNode("div", { id: "mw-content-text", style: { display: "none" } });
  const hiddenWikiInner = makeNode("div", { className: "mw-parser-output" });
  hiddenWikiInner.appendChild(makeProseP("wp1", "Hidden Wikipedia prose paragraph that must be ignored because the container has display none in DOM."));
  hiddenWiki.appendChild(hiddenWikiInner);
  h1.body.appendChild(hiddenWiki);

  const teaserArticle = makeNode("article", { id: "teaser" });
  teaserArticle.appendChild(makeProseP("tp1", "Short teaser card summary with just enough characters to exceed one hundred and fifty characters total across two short lines of summary text here."));
  h1.body.appendChild(teaserArticle);

  const mainArticle = makeNode("article", { id: "main-article" });
  const pWhitespace = makeNode("p", { id: "mp1" });
  pWhitespace.appendChild(makeText("\n   Photovoltaic systems   utilize substantial\n   semiconductor assemblies with "));
  const inlineCode = makeNode("code", { text: "inline_fn(x)" });
  inlineCode._innerHtml = "inline_fn(x)";
  pWhitespace.appendChild(inlineCode);
  pWhitespace.appendChild(makeText("\n   to convert solar radiation into electricity across modern facilities.\n"));
  const outerLi = makeNode("li", { id: "outer-li" });
  outerLi.appendChild(makeText("Outer list item wrapper describing distributed consensus protocols across networks: "));
  const nestedUl = makeNode("ul");
  const innerLi = makeProseP("inner-li", "Byzantine fault tolerance protocols require substantial quorum intersection across independent validator nodes to preserve safety.");
  innerLi.tagName = "LI";
  nestedUl.appendChild(innerLi);
  outerLi.appendChild(nestedUl);

  const linkOnlyP = makeNode("p", { id: "link-only" });
  linkOnlyP.appendChild(makeText("See also: "));
  ["Alpha Technology", "Beta Protocol", "Gamma System", "Delta Network"].forEach((lbl) => {
    const a = makeNode("a", { attrs: { href: "#" }, text: lbl });
    a._innerHtml = lbl;
    linkOnlyP.appendChild(a);
    linkOnlyP.appendChild(makeText(" "));
  });

  const breadcrumbDiv = makeNode("div", { className: "breadcrumbs" });
  breadcrumbDiv.appendChild(makeProseP("bc1", "Breadcrumb navigation trail with enough characters and words to look like prose unless breadcrumbs are excluded."));

  const hiddenOpacityP = makeProseP("op0", "Opacity zero hidden paragraph that has substantial prose length and word count but must be skipped.");
  hiddenOpacityP.style.opacity = "0";

  mainArticle.appendChild(pWhitespace);
  mainArticle.appendChild(outerLi);
  mainArticle.appendChild(linkOnlyP);
  mainArticle.appendChild(breadcrumbDiv);
  mainArticle.appendChild(hiddenOpacityP);
  h1.body.appendChild(mainArticle);

  const res1 = await h1.sendAction({ action: "SIMPLIFY_PAGE", sensitivity: "aggressive" });
  assert.strictEqual(res1.success, true);
  assert.strictEqual(h1.fetchCalls.length, 1);
  assert.strictEqual(h1.fetchCalls[0].body.mode, "llm");
  assert.strictEqual(h1.fetchCalls[0].body.sensitivity, "aggressive");
  assert.strictEqual("model" in h1.fetchCalls[0].body, false);
  // Only mp1 and inner-li should be extracted (2 paragraphs)
  assert.strictEqual(h1.fetchCalls[0].body.texts.length, 2);
  assert.strictEqual(
    h1.fetchCalls[0].body.texts[0],
    "Photovoltaic systems utilize substantial semiconductor assemblies with [[R1X]] to convert solar radiation into electricity across modern facilities."
  );

  // Test 2: HTTP 404 detail in llm mode stops after chunk 1, does not blame port 8000, surfaces detail
  const h2 = createHarness(async () => ({
    ok: false,
    status: 404,
    text: async () => JSON.stringify({ detail: "The model 'default' does not exist" }),
  }));
  const art2 = makeNode("article");
  for (let i = 0; i < 7; i++) {
    art2.appendChild(makeProseP(`p_${i}`, `Paragraph number ${i} utilizes substantial computational resources to evaluate distributed consensus reliability under heavy load.`));
  }
  h2.body.appendChild(art2);

  const res2 = await h2.sendAction({ action: "SIMPLIFY_PAGE" });
  assert.strictEqual(res2.success, false);
  assert.strictEqual(h2.fetchCalls.length, 1, "Must stop after chunk 1 on HTTP error in llm mode");
  assert.strictEqual(res2.error, "The model 'default' does not exist");
  assert.strictEqual(res2.error.includes("8000"), false);
  const toast2 = h2.doc.getElementById("readable-toast-banner");
  assert.ok(toast2 && toast2.classList.contains("readable-toast-error"));
  const status2 = await h2.sendAction({ action: "GET_STATUS" });
  assert.strictEqual(status2.error, "The model 'default' does not exist");

  // Test 3: Unexpected fallback/rules in llm mode does not report clean success
  const h3 = createHarness(async (_url, body) => ({
    ok: true,
    status: 200,
    json: async () => ({
      results: body.texts.map((t) => ({
        original: t,
        simplified_text: t,
        changed: false,
        selected_engine: "rules",
        fallback_used: true,
        fallback_reason: "LLM unavailable",
      })),
    }),
  }));
  const art3 = makeNode("article");
  art3.appendChild(makeProseP("fp1", "Paragraph requiring simplification utilizes substantial computational resources to evaluate distributed consensus reliability."));
  h3.body.appendChild(art3);
  const res3 = await h3.sendAction({ action: "SIMPLIFY_PAGE", mode: "llm" });
  assert.strictEqual(res3.success, false);
  const toast3 = h3.doc.getElementById("readable-toast-banner");
  assert.ok(toast3 && toast3.classList.contains("readable-toast-error"));

  // Test 4: SIMPLIFY_SELECTION defaults to llm and parses errData.detail
  const h4 = createHarness(async () => ({
    ok: false,
    status: 502,
    text: async () => JSON.stringify({ detail: "Groq upstream failure" }),
  }));
  await h4.sendAction({
    action: "SIMPLIFY_SELECTION",
    selectedText: "Substantial computational resources were utilized during the evaluation.",
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(h4.fetchCalls.length, 1);
  assert.strictEqual(h4.fetchCalls[0].body.mode, "llm");
  assert.strictEqual("model" in h4.fetchCalls[0].body, false);
  const toast4 = h4.doc.getElementById("readable-toast-banner");
  assert.ok(toast4 && toast4.classList.contains("readable-toast-error"));
  assert.ok(toast4.innerHTML.includes("Groq upstream failure"));

  // Test 5: Visible Wikipedia container takes priority over generic <article>
  const h5 = createHarness(async (_url, body) => ({
    ok: true,
    status: 200,
    json: async () => ({
      results: body.texts.map((t) => ({
        original: t,
        simplified_text: t,
        changed: false,
        selected_engine: "llm",
        fallback_used: false,
      })),
    }),
  }));
  const visWiki = makeNode("div", { id: "mw-content-text" });
  const visWikiInner = makeNode("div", { className: "mw-parser-output" });
  visWikiInner.appendChild(makeProseP("vw1", "Visible Wikipedia article prose paragraph containing well over one hundred and fifty characters of clear scientific text to guarantee Wikipedia container selection priority."));
  visWiki.appendChild(visWikiInner);
  const sideArticle = makeNode("article", { id: "side-art" });
  sideArticle.appendChild(makeProseP("sa1", "Generic article prose paragraph containing well over one hundred and fifty characters that should not be chosen when a visible Wikipedia container exists on the page."));
  h5.body.appendChild(sideArticle);
  h5.body.appendChild(visWiki);
  const res5 = await h5.sendAction({ action: "SIMPLIFY_PAGE" });
  assert.strictEqual(res5.success, true);
  assert.strictEqual(h5.fetchCalls[0].body.texts.length, 1);
  assert.ok(h5.fetchCalls[0].body.texts[0].startsWith("Visible Wikipedia article prose"));
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, content_js_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node behavioral test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_popup_ultra_easy_fast_clean_defaults_ui_assets(self):
        """Verify popup.html, popup.css, and content.css expose Tesla-style Simplification Level cards, Ultra Easy default, Impact banner, and Clean Reading defaults."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_dir = os.path.join(base_dir, "chrome-extension")

        with open(os.path.join(ext_dir, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()
        self.assertNotIn('id="style-select"', popup_html)
        self.assertNotIn('id="speed-select"', popup_html)
        self.assertNotIn('id="sensitivity-select"', popup_html)
        self.assertIn('id="level-profile-panel"', popup_html)
        self.assertIn('data-tier="light"', popup_html)
        self.assertIn('data-tier="standard"', popup_html)
        self.assertIn('data-tier="ultra_easy" aria-pressed="true"', popup_html)
        self.assertIn('id="engine-mode-panel"', popup_html)
        self.assertIn('id="stat-shorter"', popup_html)
        self.assertNotIn('id="btn-view-original"', popup_html)
        self.assertNotIn('id="btn-view-diff"', popup_html)
        self.assertNotIn('id="metric-grade"', popup_html)
        self.assertNotIn('id="metric-reading-ease"', popup_html)
        hl_match = re.search(r'<input[^>]*id="toggle-highlight"[^>]*>', popup_html)
        self.assertIsNotNone(hl_match)
        self.assertNotIn("checked", hl_match.group(0), "Highlight toggle must be unchecked by default")

        with open(os.path.join(ext_dir, "popup.css"), "r", encoding="utf-8") as f:
            popup_css = f.read()
        self.assertIn(".level-profile-panel", popup_css)
        self.assertIn(".level-cards-grid", popup_css)
        self.assertIn(".level-card.active", popup_css)

        with open(os.path.join(ext_dir, "content.css"), "r", encoding="utf-8") as f:
            css = f.read()
        self.assertIn("readable-gentle-settle", css)
        self.assertIn("cursor: auto !important", css)

    def test_ultra_easy_unmasking_pipelining_clean_reading_and_restore(self):
        """Node VM behavioral test for ultra_easy link unmasking, citation stripping, hero-first 2->5 pipelining, clean reading, and full restore."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        content_js_path = os.path.join(base_dir, "chrome-extension", "content.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const contentJsCode = fs.readFileSync(process.argv[1], "utf8");

function makeNode(tag, opts = {}) {
  const attrs = Object.assign({}, opts.attrs || {});
  if (opts.id) attrs.id = opts.id;
  if (opts.className) attrs.class = opts.className;
  const classSet = new Set((attrs.class || "").split(/\s+/).filter(Boolean));
  const style = Object.assign({ display: "block", visibility: "visible", opacity: "1" }, opts.style || {});

  const node = {
    nodeType: opts.nodeType || 1,
    tagName: (tag || "DIV").toUpperCase(),
    id: attrs.id || "",
    attrs,
    style,
    parentElement: null,
    parentNode: null,
    childNodes: [],
    offsetParent: {},
    offsetWidth: 400,
    offsetHeight: 40,
    isContentEditable: false,
    _rectTop: typeof opts.rectTop === "number" ? opts.rectTop : 100,
    _text: opts.text || "",
    _innerHtml: opts.innerHTML || "",
    getBoundingClientRect() {
      return { top: this._rectTop, bottom: this._rectTop + 40, left: 0, width: 400, height: 40 };
    },
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this._text + this.childNodes.map((c) => c.textContent).join("");
    },
    set textContent(v) {
      this._text = String(v);
      this.childNodes = [];
    },
    get innerText() { return this.textContent; },
    get innerHTML() {
      if (this._innerHtml) return this._innerHtml;
      return this.childNodes.map((c) => (c.nodeType === 3 ? c._text : c.outerHTML)).join("") || this._text;
    },
    set innerHTML(v) { this._innerHtml = String(v); },
    get className() { return Array.from(classSet).join(" "); },
    set className(v) {
      classSet.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach((c) => classSet.add(c));
      attrs.class = Array.from(classSet).join(" ");
    },
    get outerHTML() {
      const attrStr = Object.entries(this.attrs).map(([k, v]) => `${k}="${v}"`).join(" ");
      const open = attrStr ? `<${this.tagName.toLowerCase()} ${attrStr}>` : `<${this.tagName.toLowerCase()}>`;
      return `${open}${this.innerHTML}</${this.tagName.toLowerCase()}>`;
    },
    hasAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name); },
    getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null; },
    setAttribute(name, val) { this.attrs[name] = String(val); },
    removeAttribute(name) { delete this.attrs[name]; },
    classList: {
      add: (...cls) => cls.forEach((c) => classSet.add(c)),
      remove: (...cls) => cls.forEach((c) => classSet.delete(c)),
      contains: (c) => classSet.has(c),
    },
    matches(selectorList) {
      if (!selectorList) return false;
      return selectorList.split(",").map((s) => s.trim()).some((sel) => {
        if (!sel) return false;
        if (sel === "[hidden]") return node.hasAttribute("hidden");
        const attrMatch = sel.match(/^\[([a-zA-Z0-9_-]+)([*^$]?=)'([^']+)'\]$/);
        if (attrMatch) {
          const v = node.getAttribute(attrMatch[1]) || "";
          if (attrMatch[2] === "=") return v === attrMatch[3];
          if (attrMatch[2] === "^=") return v.startsWith(attrMatch[3]);
          if (attrMatch[2] === "*=") return v.includes(attrMatch[3]);
          return false;
        }
        if (sel.startsWith(".")) return classSet.has(sel.slice(1));
        if (sel.startsWith("#")) return node.id === sel.slice(1);
        const tagClass = sel.match(/^([a-zA-Z0-9]+)\[([a-zA-Z0-9_-]+)([*^$]?=)'([^']+)'\]$/);
        if (tagClass) {
          const v = node.getAttribute(tagClass[2]) || "";
          const ok = tagClass[3] === "^=" ? v.startsWith(tagClass[4]) : v.includes(tagClass[4]);
          return node.tagName === tagClass[1].toUpperCase() && ok;
        }
        return node.tagName === sel.toUpperCase();
      });
    },
    closest(selectorList) {
      let cur = this;
      while (cur) {
        if (cur.matches && cur.matches(selectorList)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
    querySelectorAll(selectorList) {
      const out = [];
      const walk = (cur) => {
        for (const ch of cur.childNodes) {
          if (ch.nodeType === 1) {
            if (ch.matches(selectorList)) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(this);
      return out;
    },
    querySelector(selectorList) { return this.querySelectorAll(selectorList)[0] || null; },
    appendChild(child) {
      child.parentElement = this;
      child.parentNode = this;
      this.childNodes.push(child);
      return child;
    },
    remove() {
      if (this.parentElement) {
        this.parentElement.childNodes = this.parentElement.childNodes.filter((c) => c !== this);
      }
    },
    contains(other) {
      let cur = other;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentElement;
      }
      return false;
    },
  };
  return node;
}

const body = makeNode("body");
const article = makeNode("article");
const listeners = [];
const fetchCalls = [];

// P0: above viewport (rectTop: -300), P1..P8: in/below viewport
const pAbove = makeNode("p", { id: "p_above", rectTop: -300 });
pAbove.appendChild(makeNode("#TEXT", { nodeType: 3, text: "Above viewport paragraph utilizing substantial computational infrastructure for historical testing across districts." }));

const pHero1 = makeNode("p", { id: "p_hero1", rectTop: 50 });
pHero1.appendChild(makeNode("#TEXT", { nodeType: 3, text: "Engineers systematically evaluate " }));
const linkA = makeNode("a", { attrs: { href: "https://en.wikipedia.org/wiki/Silicon" } });
linkA.appendChild(makeNode("#TEXT", { nodeType: 3, text: "monocrystalline silicon" }));
pHero1.appendChild(linkA);
pHero1.appendChild(makeNode("#TEXT", { nodeType: 3, text: " alongside " }));
const codeEl = makeNode("code");
codeEl.appendChild(makeNode("#TEXT", { nodeType: 3, text: "pv_calc()" }));
pHero1.appendChild(codeEl);
pHero1.appendChild(makeNode("#TEXT", { nodeType: 3, text: " across modern industrial power installations." }));
const supRef = makeNode("sup", { className: "reference" });
const supLink = makeNode("a", { attrs: { href: "#cite_note-57" } });
supLink.appendChild(makeNode("#TEXT", { nodeType: 3, text: "[57]" }));
supRef.appendChild(supLink);
pHero1.appendChild(supRef);

article.appendChild(pAbove);
article.appendChild(pHero1);
for (let i = 2; i <= 9; i++) {
  const p = makeNode("p", { id: `p_${i}`, rectTop: i * 100 });
  p.appendChild(makeNode("#TEXT", { nodeType: 3, text: `Viewport paragraph ${i} utilizing substantial computational resources to facilitate comprehensive evaluation.` }));
  article.appendChild(p);
}
body.appendChild(article);

const doc = {
  body,
  contains: (el) => body.contains(el),
  querySelectorAll: (sel) => body.querySelectorAll(sel),
  querySelector: (sel) => body.querySelector(sel),
  getElementById: (id) => body.querySelector(`#${id}`),
  createElement: (tag) => makeNode(tag),
  createTextNode: (t) => makeNode("#TEXT", { nodeType: 3, text: t }),
  addEventListener: () => {},
};

const sandbox = {
  window: {
    __readableInitialized: false,
    innerWidth: 1280,
    innerHeight: 800,
    scrollX: 0,
    scrollY: 0,
    getComputedStyle: (el) => el.style || { display: "block", visibility: "visible", opacity: "1" },
    getSelection: () => ({ rangeCount: 0, isCollapsed: true, toString: () => "" }),
  },
  Node: { TEXT_NODE: 3, ELEMENT_NODE: 1 },
  document: doc,
  chrome: {
    storage: { local: { get: async () => ({}) } },
    runtime: {
      onMessage: { addListener: (fn) => listeners.push(fn) },
      sendMessage: () => Promise.resolve(),
    },
  },
  fetch: async (url, init) => {
    const reqBody = JSON.parse(init.body);
    fetchCalls.push({ url, body: reqBody });
    return {
      ok: true,
      status: 200,
      json: async () => ({
        results: reqBody.texts.map((t) => ({
          original_text: t,
          simplified_text: t.includes("[[R1X]]")
            ? "Engineers check monocrystalline silicon and [[R1X]] in new plants."
            : "Teams use big computers for easy tests.",
          changed: true,
          selected_engine: "llm",
          fallback_used: false,
          original_readability: { word_count: 16, flesch_kincaid_grade: 14.0 },
          simplified_readability: { word_count: 8, flesch_kincaid_grade: 5.0 },
        })),
      }),
    };
  },
  console: { warn: () => {}, error: () => {}, debug: () => {}, log: () => {} },
  setTimeout,
  clearTimeout,
  Promise,
  Set,
  Map,
  Uint16Array,
  Array,
  Error,
  parseFloat,
  JSON,
  String,
  Math,
};
sandbox.window.window = sandbox.window;
vm.runInNewContext(contentJsCode, sandbox);

const sendAction = (msg) => new Promise((resolve) => listeners[0](msg, {}, resolve));

(async () => {
  // Verify default highlightEnabled === false before any call
  const st0 = await sendAction({ action: "GET_STATUS" });
  assert.strictEqual(st0.highlight, false, "highlightEnabled must default to false");

  const res = await sendAction({
    action: "SIMPLIFY_PAGE",
    mode: "llm",
    level: "ultra_easy",
    speed: "fast",
    packed: true,
  });
  assert.strictEqual(res.success, true);

  // 10 paragraphs total -> hero chunk 2 + chunk 5 + chunk 3 = 3 batch calls
  assert.strictEqual(fetchCalls.length, 3);
  assert.strictEqual(fetchCalls[0].body.texts.length, 2, "Hero chunk must be 2 paragraphs");
  assert.strictEqual(fetchCalls[1].body.texts.length, 5, "Second chunk must be 5 paragraphs");
  assert.strictEqual(fetchCalls[2].body.texts.length, 3, "Final chunk must be 3 paragraphs");
  assert.strictEqual(fetchCalls[0].body.packed, true);
  assert.strictEqual(fetchCalls[0].body.level, "ultra_easy");
  assert.strictEqual(fetchCalls[0].body.speed, "fast");

  // Hero-first ordering: pHero1 is first, pAbove is last!
  const heroSent = fetchCalls[0].body.texts[0];
  assert.ok(heroSent.includes("monocrystalline silicon"), "<a> text must be unwrapped into plain prose");
  assert.ok(heroSent.includes("[[R1X]]"), "<code> must stay atomic as [[R1X]]");
  assert.strictEqual(heroSent.includes("[57]"), false, "Footnote [57] must be stripped in ultra_easy");
  assert.ok(fetchCalls[2].body.texts[2].startsWith("Above viewport paragraph"), "Above-viewport paragraph must be deferred after viewport paragraphs");

  // Clean reading mode defaults: highlight-off, no title attribute, no onclick handler
  assert.ok(pHero1.classList.contains("readable-page-changed"));
  assert.ok(pHero1.classList.contains("readable-highlight-off"));
  assert.strictEqual(pHero1.hasAttribute("title"), false);
  assert.strictEqual(pHero1.onclick, null);
  assert.ok(pHero1.innerHTML.includes("<code>pv_calc()</code>"), "Atomic code tag must be restored");

  // Impact stats aggregated
  assert.strictEqual(res.stats.word_reduction_pct, 50);
  assert.strictEqual(res.stats.avg_grade_before, 14);
  assert.strictEqual(res.stats.avg_grade_after, 5);

  // Toggle highlight ON -> removes readable-highlight-off, enables title & onclick
  await sendAction({ action: "SET_HIGHLIGHT", enabled: true });
  assert.strictEqual(pHero1.classList.contains("readable-highlight-off"), false);
  assert.strictEqual(pHero1.hasAttribute("title"), true);
  assert.strictEqual(typeof pHero1.onclick, "function");

  // Restore Page -> brings back exact original HTML with link & [57] citation
  await sendAction({ action: "RESTORE_PAGE" });
  assert.strictEqual(pHero1.classList.contains("readable-page-changed"), false);
  assert.ok(pHero1.innerHTML.includes('href="https://en.wikipedia.org/wiki/Silicon"'));
  assert.ok(pHero1.innerHTML.includes("[57]"));
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, content_js_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node ultra_easy/clean-reading behavioral test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_test_page_html_escaping_and_updated_label(self):
        """Verify test-page.html escapes prose/snippets and removes stale Phase 1 Architecture label."""
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        tp_path = os.path.join(base_dir, "chrome-extension", "test-page.html")
        with open(tp_path, "r", encoding="utf-8") as f:
            tp_html = f.read()

        self.assertNotIn("(Phase 1 Architecture)", tp_html)
        self.assertIn("function escapeHtml(", tp_html)
        self.assertIn("escapeHtml(item.simplified_text)", tp_html)
        self.assertIn("escapeHtml(snippet)", tp_html)

    def test_content_js_and_popup_js_tier5_regressions(self):
        """Node vm regression tests for pure network abort, storage enum validation, <br> masking, and skipped accounting."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        content_js_path = os.path.join(base_dir, "chrome-extension", "content.js")
        popup_js_path = os.path.join(base_dir, "chrome-extension", "popup.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const contentJsCode = fs.readFileSync(process.argv[1], "utf8");
const popupJsCode = fs.readFileSync(process.argv[2], "utf8");

function makeNode(tag, opts = {}) {
  const attrs = Object.assign({}, opts.attrs || {});
  if (opts.id) attrs.id = opts.id;
  if (opts.className) attrs.class = opts.className;
  const classSet = new Set((attrs.class || "").split(/\s+/).filter(Boolean));
  const style = Object.assign({ display: "block", visibility: "visible", opacity: "1" }, opts.style || {});

  const node = {
    nodeType: opts.nodeType || 1,
    tagName: (tag || "DIV").toUpperCase(),
    id: attrs.id || "",
    attrs,
    style,
    parentElement: null,
    parentNode: null,
    childNodes: [],
    offsetParent: opts.hiddenLayout ? null : {},
    offsetWidth: opts.hiddenLayout ? 0 : 400,
    offsetHeight: opts.hiddenLayout ? 0 : 40,
    isContentEditable: false,
    _text: opts.text || "",
    _innerHtml: opts.innerHTML || "",
    _value: opts.value || "",
    checked: Boolean(opts.checked),
    get value() { return this._value; },
    set value(v) { this._value = String(v); },
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this._text + this.childNodes.map((c) => c.textContent).join("");
    },
    set textContent(v) {
      this._text = String(v);
      this.childNodes = [];
    },
    get innerText() {
      if (this.style.display === "none") return "";
      return this.textContent;
    },
    get innerHTML() {
      return this._innerHtml || this.textContent;
    },
    set innerHTML(v) {
      this._innerHtml = String(v);
    },
    get className() {
      return Array.from(classSet).join(" ");
    },
    set className(v) {
      classSet.clear();
      String(v || "").split(/\s+/).filter(Boolean).forEach((c) => classSet.add(c));
      attrs.class = Array.from(classSet).join(" ");
    },
    get outerHTML() {
      const attrStr = Object.entries(this.attrs).map(([k, v]) => `${k}="${v}"`).join(" ");
      const open = attrStr ? `<${this.tagName.toLowerCase()} ${attrStr}>` : `<${this.tagName.toLowerCase()}>`;
      return `${open}${this.innerHTML}</${this.tagName.toLowerCase()}>`;
    },
    hasAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name); },
    getAttribute(name) { return Object.prototype.hasOwnProperty.call(this.attrs, name) ? this.attrs[name] : null; },
    setAttribute(name, val) { this.attrs[name] = String(val); },
    removeAttribute(name) { delete this.attrs[name]; },
    _listeners: {},
    addEventListener(type, fn) {
      if (!this._listeners[type]) this._listeners[type] = [];
      this._listeners[type].push(fn);
    },
    click() {
      (this._listeners.click || []).forEach((fn) => fn({ target: this }));
    },
    focus() {},
    select() {},
    classList: {
      add: (...cls) => cls.forEach((c) => classSet.add(c)),
      remove: (...cls) => cls.forEach((c) => classSet.delete(c)),
      contains: (c) => classSet.has(c),
      toggle: (c, force) => {
        const shouldAdd = force !== undefined ? !!force : !classSet.has(c);
        if (shouldAdd) classSet.add(c); else classSet.delete(c);
        return shouldAdd;
      },
    },
    matches(selectorList) {
      if (!selectorList) return false;
      return selectorList.split(",").map((s) => s.trim()).some((sel) => {
        if (!sel) return false;
        if (sel === "[hidden]") return node.hasAttribute("hidden");
        const attrMatch = sel.match(/^\[([a-zA-Z0-9_-]+)='([^']+)'\]$/);
        if (attrMatch) return node.getAttribute(attrMatch[1]) === attrMatch[2];
        if (sel.startsWith(".")) return classSet.has(sel.slice(1));
        if (sel.startsWith("#")) return node.id === sel.slice(1);
        return node.tagName === sel.toUpperCase();
      });
    },
    closest(selectorList) {
      let cur = this;
      while (cur) {
        if (cur.matches && cur.matches(selectorList)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
    querySelectorAll(selectorList) {
      const out = [];
      const walk = (cur) => {
        for (const ch of cur.childNodes) {
          if (ch.nodeType === 1) {
            if (ch.matches(selectorList)) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(this);
      return out;
    },
    querySelector(selectorList) { return this.querySelectorAll(selectorList)[0] || null; },
    appendChild(child) {
      child.parentElement = this;
      child.parentNode = this;
      this.childNodes.push(child);
      return child;
    },
    remove() {
      if (this.parentElement) {
        this.parentElement.childNodes = this.parentElement.childNodes.filter((c) => c !== this);
      }
    },
    contains(other) {
      let cur = other;
      while (cur) {
        if (cur === this) return true;
        cur = cur.parentElement;
      }
      return false;
    },
  };
  return node;
}

function makeText(text) { return makeNode("#TEXT", { nodeType: 3, text }); }

function makeProseP(id, text) {
  const p = makeNode("p", { id });
  p.appendChild(makeText(text));
  return p;
}

function createContentHarness(fetchImpl, opts = {}) {
  const body = makeNode("body");
  const listeners = [];
  const fetchCalls = [];
  const doc = {
    body,
    contains: (el) => body.contains(el),
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    querySelector: (sel) => body.querySelector(sel),
    getElementById: (id) => body.querySelector(`#${id}`),
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => makeText(t),
    addEventListener: () => {},
  };
  const sandbox = {
    window: {
      __readableInitialized: false,
      innerWidth: 1280,
      scrollX: 0,
      scrollY: 0,
      getComputedStyle: (el) => el.style || { display: "block", visibility: "visible", opacity: "1" },
      getSelection: () => ({ rangeCount: 0, isCollapsed: true, toString: () => "" }),
    },
    Node: { TEXT_NODE: 3, ELEMENT_NODE: 1 },
    document: doc,
    chrome: {
      storage: { local: { get: async () => (opts.storage || {}) } },
      runtime: {
        onMessage: { addListener: (fn) => listeners.push(fn) },
        sendMessage: () => Promise.resolve(),
      },
    },
    fetch: async (url, init) => {
      const parsed = JSON.parse(init.body);
      fetchCalls.push({ url, body: parsed });
      return fetchImpl(url, parsed, fetchCalls.length);
    },
    console: { warn: () => {}, error: () => {}, debug: () => {}, log: () => {} },
    setTimeout, clearTimeout, Promise, Set, Map, Uint16Array, Array, Error, TypeError, parseFloat, JSON, String, Math,
  };
  sandbox.window.window = sandbox.window;
  vm.runInNewContext(contentJsCode, sandbox);
  const sendAction = (msg) => new Promise((resolve) => listeners[0](msg, {}, resolve));
  return { body, sendAction, fetchCalls, doc };
}

(async () => {
  // 1. Bug 7: Pure network fetch rejection in mode='llm' aborts immediately after chunk 1 (both standard & fast)
  for (const speedMode of ["standard", "fast"]) {
    const h = createContentHarness(async () => {
      throw new TypeError("Failed to fetch");
    });
    const art = makeNode("article");
    for (let i = 0; i < 12; i++) {
      art.appendChild(makeProseP(`np_${i}`, `Paragraph ${i} utilizes substantial computational resources to evaluate distributed consensus reliability.`));
    }
    h.body.appendChild(art);

    const res = await h.sendAction({ action: "SIMPLIFY_PAGE", mode: "llm", speed: speedMode });
    assert.strictEqual(res.success, false);
    assert.strictEqual(h.fetchCalls.length, 1, `Expected 1 fetch call on offline rejection in speed=${speedMode}, got ${h.fetchCalls.length}`);
    assert.ok(res.error.includes("port 8000"));
  }

  // 2. Bug 8a: content.js validates stored readable_mode & readable_sensitivity in SIMPLIFY_SELECTION & SIMPLIFY_PAGE
  const hStorage = createContentHarness(
    async () => ({
      ok: true,
      status: 200,
      json: async () => ({
        simplified_text: "Simple selected text.",
        changed: true,
        selected_engine: "llm",
        fallback_used: false,
        results: [{ simplified_text: "Simple text.", changed: false, selected_engine: "llm", fallback_used: false }],
      }),
    }),
    { storage: { readable_mode: "bogus_stale_mode", readable_sensitivity: "bogus_sens", readable_level: "bogus_level", readable_speed: "bogus_speed" } }
  );
  const pSto = makeProseP("ps1", "Substantial computational resources were utilized during the evaluation across all cluster nodes.");
  const artSto = makeNode("article");
  artSto.appendChild(pSto);
  hStorage.body.appendChild(artSto);

  await hStorage.sendAction({
    action: "SIMPLIFY_SELECTION",
    selectedText: "Substantial computational resources were utilized during the evaluation.",
  });
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(hStorage.fetchCalls[0].body.mode, "llm");
  assert.strictEqual(hStorage.fetchCalls[0].body.sensitivity, "noticeable");
  assert.strictEqual(hStorage.fetchCalls[0].body.level, "ultra_easy");
  assert.strictEqual(hStorage.fetchCalls[0].body.speed, "fast");

  await hStorage.sendAction({ action: "SIMPLIFY_PAGE", mode: "bogus_mode", sensitivity: "bogus_sens", level: "bogus_level", speed: "bogus_speed" });
  assert.strictEqual(hStorage.fetchCalls[1].body.mode, "llm");
  assert.strictEqual(hStorage.fetchCalls[1].body.sensitivity, "noticeable");
  assert.strictEqual(hStorage.fetchCalls[1].body.level, "balanced");
  assert.strictEqual(hStorage.fetchCalls[1].body.speed, "fast");

  // 3. Bug 8b: popup.js validates readable_mode & readable_tier against VALID_MODES & SIMPLIFICATION_TIERS
  const popupBody = makeNode("body");
  const ids = [
    "tab-btn-page", "tab-btn-scratchpad", "tab-page", "tab-scratchpad",
    "api-status-badge", "api-status-text", "link-benchmark",
    "mode-select", "toggle-highlight",
    "btn-toggle-simplification", "btn-text", "btn-icon",
    "progress-container", "progress-bar-fill", "progress-status-text", "progress-percentage", "progress-detail",
    "status-container", "status-spinner", "status-message", "stat-engine-badge",
    "stat-processed", "stat-changed", "stat-unchanged", "stat-skipped", "stat-kept", "stat-fallback",
    "scratchpad-input", "scratchpad-char-count", "btn-clear-scratchpad", "btn-paste-selection",
    "scratchpad-mode-select", "btn-scratchpad-simplify", "scratchpad-status", "scratchpad-spinner",
    "scratchpad-status-text", "scratchpad-output-card", "btn-view-simplified", "btn-view-original",
    "btn-view-diff", "btn-copy-simplified", "copy-icon", "copy-label", "metric-grade",
    "metric-reading-ease", "metric-change", "output-simplified-panel", "output-original-panel",
    "output-diff-panel", "output-simplified-text", "output-original-text",
    "diff-original-content", "diff-simplified-content",
  ];
  const elMap = {};
  ids.forEach((id) => { elMap[id] = makeNode("div", { id }); });
  elMap["mode-select"].value = "llm";
  elMap["scratchpad-mode-select"].value = "llm";

  const tierCards = ["light", "standard", "ultra_easy"].map((tier) => {
    const card = makeNode("button", {
      id: `level-card-${tier}`,
      className: tier === "ultra_easy" ? "level-card active" : "level-card",
      attrs: { "data-tier": tier, "aria-pressed": tier === "ultra_easy" ? "true" : "false" },
    });
    return card;
  });

  const savedStorageUpdates = [];
  let domLoadedCb = null;
  const popupSandbox = {
    document: {
      body: popupBody,
      getElementById: (id) => elMap[id] || null,
      querySelectorAll: (sel) => (sel === ".level-card" ? tierCards : []),
      addEventListener: (evt, fn) => { if (evt === "DOMContentLoaded") domLoadedCb = fn; },
    },
    chrome: {
      storage: {
        local: {
          get: (_keys, cb) => cb({
            readable_mode: "bogus_mode",
            readable_tier: "bogus_tier",
          }),
          set: (obj) => { savedStorageUpdates.push(obj); },
        },
      },
      tabs: { query: async () => [], sendMessage: async () => null },
      runtime: { onMessage: { addListener: () => {} } },
    },
    fetch: async () => ({ ok: true, json: async () => ({ status: "ok", provider: "groq" }) }),
    AbortController: class { abort() {} },
    setTimeout, clearTimeout, Promise, Set, Map, Uint16Array, Array, Object, String, Error, JSON, Math,
    console: { debug: () => {}, warn: () => {}, error: () => {}, log: () => {} },
  };
  vm.runInNewContext(popupJsCode, popupSandbox);
  await domLoadedCb();
  assert.strictEqual(elMap["mode-select"].value, "llm");
  assert.strictEqual(elMap["scratchpad-mode-select"].value, "llm");
  assert.strictEqual(tierCards[0].classList.contains("active"), false);
  assert.strictEqual(tierCards[1].classList.contains("active"), false);
  assert.strictEqual(tierCards[2].classList.contains("active"), true);
  assert.strictEqual(tierCards[2].getAttribute("aria-pressed"), "true");
  // Initial load with bogus/missing tier immediately syncs storage to default ultra_easy + fast
  assert.deepEqual(savedStorageUpdates[0], {
    readable_tier: "ultra_easy",
    readable_level: "ultra_easy",
    readable_sensitivity: "noticeable",
    readable_speed: "fast",
  });

  // Clicking Light and Standard cards persists expected tier + locked fast speed
  tierCards[0].click();
  assert.strictEqual(tierCards[0].classList.contains("active"), true);
  assert.strictEqual(tierCards[2].classList.contains("active"), false);
  assert.deepEqual(savedStorageUpdates[savedStorageUpdates.length - 1], {
    readable_tier: "light",
    readable_level: "balanced",
    readable_sensitivity: "noticeable",
    readable_speed: "fast",
  });
  tierCards[1].click();
  assert.deepEqual(savedStorageUpdates[savedStorageUpdates.length - 1], {
    readable_tier: "standard",
    readable_level: "balanced",
    readable_sensitivity: "subtle",
    readable_speed: "fast",
  });

  // content.js selection simplification resolves readable_tier authoritatively and locks speed="fast"
  const hSelTier = createContentHarness(
    async (_url, body) => ({
      ok: true,
      status: 200,
      json: async () => ({ simplified_text: body.text, changed: false, selected_engine: "llm", fallback_used: false }),
    }),
    { storage: { readable_tier: "standard", readable_speed: "standard" } }
  );
  await hSelTier.sendAction({ action: "SIMPLIFY_SELECTION", selectedText: "Complex academic clause." });
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(hSelTier.fetchCalls.length, 1);
  assert.strictEqual(hSelTier.fetchCalls[0].body.level, "balanced");
  assert.strictEqual(hSelTier.fetchCalls[0].body.sensitivity, "subtle");
  assert.strictEqual(hSelTier.fetchCalls[0].body.speed, "fast");

  // 4. Bug 9: <br> preserves boundary whitespace during maskElementContent
  const hBr = createContentHarness(async (_url, body) => ({
    ok: true,
    status: 200,
    json: async () => ({
      results: body.texts.map((t) => ({
        original: t,
        simplified_text: t,
        changed: false,
        selected_engine: "llm",
        fallback_used: false,
      })),
    }),
  }));
  const artBr = makeNode("article");
  const pBr = makeNode("p", { id: "br_p" });
  pBr.appendChild(makeText("The committee utilized substantial computational resources."));
  pBr.appendChild(makeNode("br"));
  pBr.appendChild(makeText("Subsequently, investigators evaluated distributed consensus protocols."));
  artBr.appendChild(pBr);
  hBr.body.appendChild(artBr);
  await hBr.sendAction({ action: "SIMPLIFY_PAGE" });
  assert.strictEqual(
    hBr.fetchCalls[0].body.texts[0],
    "The committee utilized substantial computational resources. Subsequently, investigators evaluated distributed consensus protocols."
  );

  // 5. Bug 11: status === "skipped" items are not double-counted in processed & unchanged
  const hSkip = createContentHarness(async (_url, body) => ({
    ok: true,
    status: 200,
    json: async () => ({
      results: body.texts.map((t) => ({
        original: t,
        simplified_text: t,
        changed: false,
        status: "skipped",
        selected_engine: "none",
        fallback_used: false,
      })),
      skipped: 1,
      kept: 0,
    }),
  }));
  const artSkip = makeNode("article");
  artSkip.appendChild(makeProseP("sp1", "Paragraph containing enough prose length and words to be sent to backend batch endpoint."));
  hSkip.body.appendChild(artSkip);
  const resSkip = await hSkip.sendAction({ action: "SIMPLIFY_PAGE" });
  assert.strictEqual(resSkip.success, true);
  assert.strictEqual(resSkip.stats.processed, 0);
  assert.strictEqual(resSkip.stats.unchanged, 0);
  assert.strictEqual(resSkip.stats.skipped, 1);
  assert.strictEqual(resSkip.stats.kept, 0);
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, content_js_path, popup_js_path],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node Tier 5 regression test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_page_appearance_tab_assets_and_zero_emojis(self):
        """Verify Page Appearance UI assets, OpenDyslexic font files, manifest WAR, and zero emojis."""
        import json
        import re

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_dir = os.path.join(repo_root, "chrome-extension")
        manifest_path = os.path.join(ext_dir, "manifest.json")
        popup_html_path = os.path.join(ext_dir, "popup.html")
        popup_css_path = os.path.join(ext_dir, "popup.css")
        popup_js_path = os.path.join(ext_dir, "popup.js")
        content_js_path = os.path.join(ext_dir, "content.js")

        # 1. Manifest & local OpenDyslexic font files
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        war = manifest.get("web_accessible_resources", [])
        self.assertTrue(
            any("fonts/*.woff2" in entry.get("resources", []) for entry in war),
            "manifest.json must expose fonts/*.woff2 in web_accessible_resources",
        )
        for fname in ("OpenDyslexic-Regular.woff2", "OpenDyslexic-Bold.woff2"):
            fpath = os.path.join(ext_dir, "fonts", fname)
            self.assertTrue(os.path.isfile(fpath), f"Missing font file: {fpath}")
            self.assertGreater(os.path.getsize(fpath), 10000, f"Font file too small: {fpath}")

        # 2. popup.html & popup.css checks
        with open(popup_html_path, "r", encoding="utf-8") as f:
            popup_html = f.read()
        for required_id in (
            'id="tab-btn-appearance"',
            'id="tab-appearance"',
            'id="appearance-font"',
            'value="opendyslexic"',
            'id="appearance-font-size"',
            'id="appearance-line-height"',
            'id="appearance-text-color"',
            'id="appearance-bg-color"',
            'id="appearance-preview"',
            'id="btn-reset-appearance"',
            'data-preset="default"',
            'data-preset="dyslexia"',
            'data-preset="warm"',
            'data-preset="dark"',
        ):
            self.assertIn(required_id, popup_html, f"popup.html missing {required_id}")

        with open(popup_css_path, "r", encoding="utf-8") as f:
            popup_css = f.read()
        self.assertIn("OpenDyslexic-Regular.woff2", popup_css)
        self.assertIn("@font-face", popup_css)

        # 3. Zero emojis across extension frontend files
        emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
        for path in (popup_html_path, popup_css_path, popup_js_path, content_js_path):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            matches = emoji_re.findall(text)
            self.assertEqual(matches, [], f"Emoji(s) found in {path}: {matches}")

    def test_page_appearance_popup_and_content_vm(self):
        """Node VM test for Page Appearance persistence, live APPLY_APPEARANCE sync, OpenDyslexic injection, and restore."""
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        content_js_path = os.path.join(repo_root, "chrome-extension", "content.js")
        popup_js_path = os.path.join(repo_root, "chrome-extension", "popup.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const contentCode = fs.readFileSync(process.argv[1], "utf8");
const popupCode = fs.readFileSync(process.argv[2], "utf8");

function makePopupEl(id, extra = {}) {
  const classes = new Set(extra.classes || []);
  const attrs = Object.assign({}, extra.attrs || {});
  const listeners = {};
  return {
    id,
    value: extra.value || "",
    checked: Boolean(extra.checked),
    disabled: false,
    textContent: "",
    innerHTML: "",
    style: {},
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      toggle: (c, force) => {
        if (force === undefined) {
          if (classes.has(c)) classes.delete(c); else classes.add(c);
        } else if (force) classes.add(c); else classes.delete(c);
      },
      contains: (c) => classes.has(c),
    },
    setAttribute: (k, v) => { attrs[k] = String(v); },
    getAttribute: (k) => (k in attrs ? attrs[k] : null),
    addEventListener: (ev, fn) => {
      if (!listeners[ev]) listeners[ev] = [];
      listeners[ev].push(fn);
    },
    click: () => (listeners.click || []).forEach((fn) => fn({ target: null })),
    dispatch: (ev) => (listeners[ev] || []).forEach((fn) => fn({ target: null })),
    focus: () => {},
  };
}

(async () => {
  // 1. Test popup.js appearance persistence & APPLY_APPEARANCE broadcast
  const elements = {};
  const ids = [
    "tab-btn-page", "tab-btn-scratchpad", "tab-btn-appearance",
    "tab-page", "tab-scratchpad", "tab-appearance",
    "api-status-badge", "api-status-text", "btn-toggle-debug", "debug-panel", "link-benchmark",
    "mode-select", "toggle-highlight", "btn-toggle-simplification", "btn-text", "btn-icon",
    "progress-container", "progress-bar-fill", "progress-status-text", "progress-percentage", "progress-detail",
    "status-container", "status-spinner", "status-message", "stat-engine-badge",
    "stat-processed", "stat-changed", "stat-unchanged", "stat-skipped", "stat-kept", "stat-fallback",
    "scratchpad-input", "scratchpad-char-count", "btn-clear-scratchpad", "btn-paste-selection",
    "scratchpad-mode-select", "btn-scratchpad-simplify", "scratchpad-status", "scratchpad-spinner", "scratchpad-status-text",
    "scratchpad-output-card", "btn-copy-simplified", "copy-icon", "copy-label",
    "output-simplified-panel", "output-simplified-text",
    "appearance-font", "appearance-font-size", "appearance-font-size-val", "btn-auto-font-size",
    "appearance-line-height", "appearance-line-height-val", "btn-auto-line-height",
    "appearance-text-color", "appearance-text-color-val", "btn-auto-text-color",
    "appearance-bg-color", "appearance-bg-color-val", "btn-auto-bg-color",
    "appearance-preview", "btn-reset-appearance"
  ];
  ids.forEach((id) => { elements[id] = makePopupEl(id); });
  const presetBtns = [
    makePopupEl("preset-default", { attrs: { "data-preset": "default" } }),
    makePopupEl("preset-dyslexia", { attrs: { "data-preset": "dyslexia" } }),
    makePopupEl("preset-warm", { attrs: { "data-preset": "warm" } }),
    makePopupEl("preset-dark", { attrs: { "data-preset": "dark" } }),
  ];

  const storageState = {
    readable_appearance: {
      preset: "warm",
      fontFamily: "georgia",
      fontSize: 20,
      lineHeight: 1.8,
      textColor: "#292524",
      backgroundColor: "#fef9ef",
    },
  };
  const sentTabMessages = [];
  let domLoadedCb = null;

  const popupCtx = {
    console, setTimeout, clearTimeout,
    fetch: async () => ({ ok: true, json: async () => ({ status: "ok" }) }),
    document: {
      getElementById: (id) => elements[id] || null,
      querySelectorAll: (sel) => (sel === ".preset-btn" ? presetBtns : []),
      addEventListener: (ev, fn) => { if (ev === "DOMContentLoaded") domLoadedCb = fn; },
      createElement: () => makePopupEl("tmp"),
      body: { appendChild: () => {} },
    },
    chrome: {
      storage: {
        local: {
          get: (_keys, cb) => cb({ ...storageState }),
          set: (obj) => Object.assign(storageState, obj),
        },
      },
      tabs: {
        query: async () => [{ id: 77 }],
        sendMessage: async (tabId, msg) => {
          sentTabMessages.push({ tabId, msg });
          return { isSimplified: false, selectedText: "" };
        },
      },
      runtime: { onMessage: { addListener: () => {} } },
    },
  };

  vm.runInNewContext(popupCode, popupCtx);
  assert.ok(domLoadedCb);
  await domLoadedCb();

  // Loaded stored appearance into controls and preview
  assert.strictEqual(elements["appearance-font"].value, "georgia");
  assert.strictEqual(elements["appearance-font-size-val"].textContent, "20px");
  assert.strictEqual(elements["appearance-line-height-val"].textContent, "1.8");
  assert.strictEqual(elements["appearance-preview"].style.fontSize, "20px");
  assert.strictEqual(elements["appearance-preview"].style.backgroundColor, "#fef9ef");

  // Click Dyslexia Friendly preset
  presetBtns[1].click();
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(storageState.readable_appearance.fontFamily, "opendyslexic");
  assert.strictEqual(storageState.readable_appearance.backgroundColor, "#fdf6e3");
  assert.strictEqual(elements["appearance-preview"].style.fontFamily, '"OpenDyslexic", sans-serif');
  const applyMsg = sentTabMessages.find((m) => m.msg && m.msg.action === "APPLY_APPEARANCE");
  assert.ok(applyMsg, "popup should broadcast APPLY_APPEARANCE to active tab");
  assert.strictEqual(applyMsg.msg.appearance.fontFamily, "opendyslexic");

  // Reset to Default
  elements["btn-reset-appearance"].click();
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(storageState.readable_appearance.fontFamily, "default");
  assert.strictEqual(storageState.readable_appearance.fontSize, null);
  assert.strictEqual(storageState.readable_appearance.backgroundColor, "");

  // 2. Test content.js appearance injection, live APPLY_APPEARANCE, and RESTORE_PAGE cleanup
  const styleNodes = new Map();
  let messageHandler = null;
  const headNode = {
    appendChild: (el) => {
      if (el && el.id) styleNodes.set(el.id, el);
    },
  };
  let storageChangedCb = null;
  const contentCtx = {
    console, setTimeout, clearTimeout,
    Node: { ELEMENT_NODE: 1, TEXT_NODE: 3 },
    window: {
      getSelection: () => ({ rangeCount: 0, isCollapsed: true, toString: () => "" }),
      getComputedStyle: () => ({ display: "block", visibility: "visible", opacity: "1" }),
      innerWidth: 1024, scrollX: 0, scrollY: 0,
    },
    document: {
      head: headNode,
      documentElement: headNode,
      body: { appendChild: () => {}, contains: () => false },
      getElementById: (id) => styleNodes.get(id) || null,
      createElement: (tag) => ({ tagName: tag.toUpperCase(), id: "", textContent: "", parentNode: headNode }),
      querySelectorAll: () => [],
      addEventListener: () => {},
      contains: () => true,
    },
    chrome: {
      storage: {
        local: {
          get: async () => ({
            readable_appearance: {
              fontFamily: "opendyslexic",
              fontSize: 19,
              lineHeight: 1.7,
              textColor: "#1e293b",
              backgroundColor: "#fdf6e3",
            },
          }),
        },
        onChanged: {
          addListener: (fn) => { storageChangedCb = fn; },
        },
      },
      runtime: {
        getURL: (p) => `chrome-extension://test-id/${p}`,
        onMessage: { addListener: (fn) => { messageHandler = fn; } },
        sendMessage: async () => {},
      },
    },
  };

  vm.runInNewContext(contentCode, contentCtx);
  await new Promise((r) => setTimeout(r, 20));

  const fontStyle = styleNodes.get("readable-font-style");
  assert.ok(fontStyle, "OpenDyslexic @font-face style should be injected");
  assert.ok(fontStyle.textContent.includes("chrome-extension://test-id/fonts/OpenDyslexic-Regular.woff2"));

  const appStyle = styleNodes.get("readable-appearance-style");
  assert.ok(appStyle, "readable-appearance-style should be injected");
  assert.ok(appStyle.textContent.includes('.readable-page-changed[data-readable-view="simplified"]'));
  assert.ok(appStyle.textContent.includes('.readable-page-changed[data-readable-view="simplified"]:hover'));
  assert.ok(appStyle.textContent.includes('.readable-page-changed[data-readable-view="simplified"] a'));
  assert.ok(appStyle.textContent.includes('"OpenDyslexic"'));
  assert.ok(appStyle.textContent.includes("font-size: 19px !important;"));
  assert.ok(appStyle.textContent.includes("background-color: #fdf6e3 !important;"));

  // Live update via APPLY_APPEARANCE
  let resp = null;
  messageHandler({
    action: "APPLY_APPEARANCE",
    appearance: { fontFamily: "verdana", fontSize: 22, lineHeight: 1.9, textColor: "#ffffff", backgroundColor: "#0f172a" },
  }, {}, (r) => { resp = r; });
  assert.strictEqual(resp.success, true);
  assert.ok(appStyle.textContent.includes("Verdana"));
  assert.ok(appStyle.textContent.includes("font-size: 22px !important;"));
  assert.ok(appStyle.textContent.includes("background-color: #0f172a !important;"));

  // Cross-tab storage.onChanged sync and clear
  assert.ok(storageChangedCb, "content.js should register chrome.storage.onChanged listener");
  storageChangedCb({
    readable_appearance: {
      newValue: { fontFamily: "georgia", fontSize: 16, lineHeight: 1.5, textColor: "", backgroundColor: "" },
    },
  }, "local");
  assert.ok(appStyle.textContent.includes("Georgia"));
  storageChangedCb({ readable_appearance: { newValue: undefined } }, "local");
  assert.strictEqual(appStyle.textContent, "");

  // Re-apply then RESTORE_PAGE clears appearance style
  messageHandler({
    action: "APPLY_APPEARANCE",
    appearance: { fontFamily: "verdana", fontSize: 22, lineHeight: 1.9, textColor: "#ffffff", backgroundColor: "#0f172a" },
  }, {}, (r) => { resp = r; });
  assert.ok(appStyle.textContent.includes("Verdana"));
  messageHandler({ action: "RESTORE_PAGE" }, {}, (r) => { resp = r; });
  assert.strictEqual(resp.success, true);
  assert.strictEqual(appStyle.textContent, "");
  process.exit(0);
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, content_js_path, popup_js_path],
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node Page Appearance VM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_tab_reorder_tts_ui_assets_and_zero_emojis(self):
        """Verify tab bar order (Page Simplifier -> Appearance -> split Paste + Speech), TTS UI, manifest tts permission, and zero emojis."""
        import json
        import re

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        ext_dir = os.path.join(repo_root, "chrome-extension")

        with open(os.path.join(ext_dir, "manifest.json"), "r", encoding="utf-8") as f:
            manifest = json.load(f)
        self.assertIn("tts", manifest.get("permissions", []))

        with open(os.path.join(ext_dir, "popup.html"), "r", encoding="utf-8") as f:
            popup_html = f.read()

        idx_page = popup_html.find('id="tab-btn-page"')
        idx_appearance = popup_html.find('id="tab-btn-appearance"')
        idx_split = popup_html.find('class="tab-split-group"')
        idx_paste = popup_html.find('id="tab-btn-scratchpad"')
        idx_speech = popup_html.find('id="tab-btn-tts"')
        self.assertTrue(
            0 < idx_page < idx_appearance < idx_split < idx_paste < idx_speech,
            "Tab bar must be ordered: Page Simplifier -> Appearance -> split(Paste, Speech)",
        )

        for required_id in (
            'id="tab-tts"',
            'id="tts-source-page"',
            'id="tts-source-scratchpad"',
            'id="tts-status-title"',
            'id="tts-status-preview"',
            'id="btn-tts-prev"',
            'id="btn-tts-play-pause"',
            'id="btn-tts-stop"',
            'id="btn-tts-next"',
            'id="tts-speed-slider"',
            'id="tts-speed-val"',
            'class="tts-speed-pill"',
            'id="tts-voice-select"',
        ):
            self.assertIn(required_id, popup_html, f"popup.html missing {required_id}")

        emoji_re = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
        for fname in ("popup.html", "popup.css", "popup.js", "content.js", "content.css", "background.js"):
            fpath = os.path.join(ext_dir, fname)
            with open(fpath, "r", encoding="utf-8") as f:
                text = f.read()
            matches = emoji_re.findall(text)
            self.assertEqual(matches, [], f"Emoji(s) found in {fname}: {matches}")

    def test_background_tts_controller_vm(self):
        """Node VM test for background.js TTS playback, mid-utterance rate/voice switching, pause/resume, and stop."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        bg_js_path = os.path.join(repo_root, "chrome-extension", "background.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const bgCode = fs.readFileSync(process.argv[1], "utf8");

const speakCalls = [];
let stopCount = 0;
const runtimeMessages = [];
const tabMessages = [];
let runtimeListener = null;

const ctx = {
  console, setTimeout, clearTimeout, Promise, Array, Object, Number, String, Math, Boolean,
  chrome: {
    contextMenus: {
      create: () => {},
      onClicked: { addListener: () => {} },
    },
    runtime: {
      onInstalled: { addListener: () => {} },
      onMessage: { addListener: (fn) => { runtimeListener = fn; } },
      sendMessage: (msg) => {
        runtimeMessages.push(msg);
        return Promise.resolve();
      },
    },
    tabs: {
      sendMessage: (tabId, msg) => {
        tabMessages.push({ tabId, msg });
        return Promise.resolve();
      },
    },
    tts: {
      getVoices: (cb) => cb([
        { voiceName: "Albert", lang: "en-US", remote: false },
        { voiceName: "Samantha", lang: "en-US", remote: false },
        { voiceName: "Amelie", lang: "fr-FR", remote: false },
      ]),
      speak: (text, opts) => {
        speakCalls.push({ text, opts });
      },
      stop: () => {
        stopCount += 1;
      },
    },
  },
};

vm.runInNewContext(bgCode, ctx);
assert.ok(runtimeListener, "background.js must register runtime.onMessage listener");

const sendBg = (msg) => new Promise((resolve) => {
  let responded = false;
  const isAsync = runtimeListener(msg, {}, (res) => {
    responded = true;
    resolve(res);
  });
  if (!isAsync && !responded) resolve(undefined);
});

(async () => {
  // 1. Voice filtering & ranking
  const voicesRes = await sendBg({ action: "TTS_GET_VOICES" });
  assert.strictEqual(voicesRes.voices.length, 2, "French voice should be filtered when English voices exist");
  assert.strictEqual(voicesRes.voices[0].voiceName, "Samantha", "Natural/preferred English voice ranked first");

  // 2. Empty items guard
  const emptyRes = await sendBg({ action: "TTS_PLAY", items: ["   "] });
  assert.strictEqual(emptyRes.success, false);

  // 3. Play 2 paragraphs, simulate word event, then change rate mid-utterance
  const p1 = "The quick brown fox jumps over the lazy dog.";
  const p2 = "Second simplified paragraph follows.";
  const playRes = await sendBg({
    action: "TTS_PLAY",
    items: [p1, p2],
    rate: 1.0,
    voiceName: "Samantha",
    source: "page",
    tabId: 42,
  });
  assert.strictEqual(playRes.success, true);
  assert.strictEqual(playRes.state.isPlaying, true);
  assert.strictEqual(speakCalls.length, 1);
  assert.strictEqual(speakCalls[0].text, p1);
  assert.strictEqual(speakCalls[0].opts.rate, 1.0);

  // Simulate word boundary at "fox " (index 16)
  speakCalls[0].opts.onEvent({ type: "word", charIndex: 16 });

  // Change speed in real time to 1.5x -> must resume from index 16, not restart from 0
  const rateRes = await sendBg({ action: "TTS_SET_RATE", rate: 1.5 });
  assert.strictEqual(rateRes.state.rate, 1.5);
  assert.strictEqual(speakCalls.length, 2);
  assert.strictEqual(speakCalls[1].text, p1.slice(16));
  assert.strictEqual(speakCalls[1].opts.rate, 1.5);

  // Stale interrupted event from utterance 0 must be ignored
  speakCalls[0].opts.onEvent({ type: "interrupted" });
  const stAfterStale = await sendBg({ action: "TTS_GET_STATE" });
  assert.strictEqual(stAfterStale.state.isPlaying, true, "Stale interrupted event must not stop current utterance");

  // Switch voice in real time while speaking
  speakCalls[1].opts.onEvent({ type: "word", charIndex: 4 }); // 16 + 4 = 20 ("jumps...")
  const voiceRes = await sendBg({ action: "TTS_SET_VOICE", voiceName: "Albert" });
  assert.strictEqual(voiceRes.state.voiceName, "Albert");
  assert.strictEqual(speakCalls.length, 3);
  assert.strictEqual(speakCalls[2].text, p1.slice(20));
  assert.strictEqual(speakCalls[2].opts.voiceName, "Albert");

  // Pause & Resume preserve offset
  const pauseRes = await sendBg({ action: "TTS_PAUSE" });
  assert.strictEqual(pauseRes.state.isPlaying, false);
  assert.strictEqual(pauseRes.state.isPaused, true);
  const resumeRes = await sendBg({ action: "TTS_RESUME" });
  assert.strictEqual(resumeRes.state.isPlaying, true);
  assert.strictEqual(speakCalls.length, 4);
  assert.strictEqual(speakCalls[3].text, p1.slice(20));

  // Utterance end advances to p2
  speakCalls[3].opts.onEvent({ type: "end" });
  assert.strictEqual(speakCalls.length, 5);
  assert.strictEqual(speakCalls[4].text, p2);
  assert.ok(tabMessages.some((m) => m.tabId === 42 && m.msg.action === "HIGHLIGHT_TTS_PARAGRAPH" && m.msg.index === 1));

  // Rate clamping
  const clampLow = await sendBg({ action: "TTS_SET_RATE", rate: 0.1 });
  assert.strictEqual(clampLow.state.rate, 0.5);
  const clampHigh = await sendBg({ action: "TTS_SET_RATE", rate: 5.0 });
  assert.strictEqual(clampHigh.state.rate, 2.0);

  // Stop resets state and clears highlight
  const stopRes = await sendBg({ action: "TTS_STOP" });
  assert.strictEqual(stopRes.state.isPlaying, false);
  assert.strictEqual(stopRes.state.isPaused, false);
  assert.strictEqual(stopRes.state.currentIndex, 0);
  const lastTabMsg = tabMessages[tabMessages.length - 1];
  assert.strictEqual(lastTabMsg.msg.action, "HIGHLIGHT_TTS_PARAGRAPH");
  assert.strictEqual(lastTabMsg.msg.index, -1);
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, bg_js_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node background TTS VM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_content_js_get_simplified_texts_and_tts_highlight_vm(self):
        """Node VM test for content.js GET_SIMPLIFIED_TEXTS, HIGHLIGHT_TTS_PARAGRAPH, and RESTORE_PAGE cleanup."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        content_js_path = os.path.join(repo_root, "chrome-extension", "content.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const contentCode = fs.readFileSync(process.argv[1], "utf8");

function makeNode(tag, opts = {}) {
  const classes = new Set();
  const attrs = {};
  const node = {
    nodeType: opts.nodeType || 1,
    tagName: (tag || "DIV").toUpperCase(),
    id: opts.id || "",
    style: { display: "block", visibility: "visible", opacity: "1" },
    parentElement: null,
    parentNode: null,
    childNodes: [],
    offsetParent: {},
    offsetWidth: 500,
    offsetHeight: 40,
    isContentEditable: false,
    _text: opts.text || "",
    _innerHtml: "",
    get textContent() {
      if (this.nodeType === 3) return this._text;
      return this._text + this.childNodes.map((c) => c.textContent).join("");
    },
    set textContent(v) {
      this._text = String(v);
      this.childNodes = [];
    },
    get innerText() { return this.textContent; },
    get innerHTML() { return this._innerHtml || this.textContent; },
    set innerHTML(v) { this._innerHtml = String(v); this._text = String(v).replace(/<[^>]+>/g, ""); this.childNodes = []; },
    get outerHTML() { return `<${this.tagName.toLowerCase()}>${this.innerHTML}</${this.tagName.toLowerCase()}>`; },
    hasAttribute: (k) => k in attrs,
    getAttribute: (k) => (k in attrs ? attrs[k] : null),
    setAttribute: (k, v) => { attrs[k] = String(v); },
    removeAttribute: (k) => { delete attrs[k]; },
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      contains: (c) => classes.has(c),
    },
    matches: (sel) => sel.split(",").map((s) => s.trim()).some((s) => {
      if (s.startsWith(".")) return classes.has(s.slice(1));
      if (s.startsWith("#")) return node.id === s.slice(1);
      return node.tagName === s.toUpperCase();
    }),
    closest: () => null,
    querySelectorAll: (sel) => {
      const out = [];
      const walk = (cur) => {
        for (const ch of cur.childNodes) {
          if (ch.nodeType === 1) {
            if (ch.matches(sel)) out.push(ch);
            walk(ch);
          }
        }
      };
      walk(node);
      return out;
    },
    querySelector: (sel) => node.querySelectorAll(sel)[0] || null,
    appendChild: (ch) => { ch.parentElement = node; ch.parentNode = node; node.childNodes.push(ch); return ch; },
    remove: () => {
      if (node.parentElement) {
        node.parentElement.childNodes = node.parentElement.childNodes.filter((c) => c !== node);
        node.parentElement = null;
        node.parentNode = null;
      }
    },
    contains: (other) => {
      let cur = other;
      while (cur) { if (cur === node) return true; cur = cur.parentElement; }
      return false;
    },
    getBoundingClientRect: () => ({ top: 100, bottom: 140, left: 0, right: 500, width: 500, height: 40 }),
    scrollIntoView: () => {},
  };
  return node;
}

const body = makeNode("body");
const art = makeNode("article");
const p1 = makeNode("p", { id: "p1" });
p1.appendChild(makeNode("#TEXT", { nodeType: 3, text: "First complicated paragraph utilizing extensive computational terminology for automated verification and readability testing." }));
const p2 = makeNode("p", { id: "p2" });
p2.appendChild(makeNode("#TEXT", { nodeType: 3, text: "Second complicated paragraph demonstrating subsequent readability processing across multiple sentences in the article." }));
art.appendChild(p1);
art.appendChild(p2);
body.appendChild(art);

let msgHandler = null;
const ctx = {
  console, setTimeout, clearTimeout, Promise, Set, Map, Uint16Array, Array, Error, parseFloat, JSON, String, Math,
  Node: { ELEMENT_NODE: 1, TEXT_NODE: 3, DOCUMENT_POSITION_FOLLOWING: 4, DOCUMENT_POSITION_PRECEDING: 2 },
  window: {
    innerWidth: 1024, innerHeight: 800, scrollX: 0, scrollY: 0,
    getComputedStyle: () => ({ display: "block", visibility: "visible", opacity: "1" }),
    getSelection: () => ({ rangeCount: 0, isCollapsed: true, toString: () => "" }),
  },
  document: {
    body,
    contains: (el) => body.contains(el),
    querySelectorAll: (sel) => body.querySelectorAll(sel),
    querySelector: (sel) => body.querySelector(sel),
    getElementById: (id) => body.querySelector(`#${id}`),
    createElement: (tag) => makeNode(tag),
    createTextNode: (t) => makeNode("#TEXT", { nodeType: 3, text: t }),
    addEventListener: () => {},
  },
  chrome: {
    storage: { local: { get: async () => ({}) } },
    runtime: {
      onMessage: { addListener: (fn) => { msgHandler = fn; } },
      sendMessage: () => Promise.resolve(),
    },
  },
  fetch: async (_url, init) => {
    const req = JSON.parse(init.body);
    return {
      ok: true,
      json: async () => ({
        results: req.texts.map((_, i) => ({
          simplified_text: i === 0 ? "Simple first paragraph." : "Simple second paragraph.",
          changed: true,
          fallback_used: false,
          selected_engine: "llm",
        })),
      }),
    };
  },
};

vm.runInNewContext(contentCode, ctx);
const send = (msg) => new Promise((resolve) => msgHandler(msg, {}, resolve));

(async () => {
  await send({ action: "SIMPLIFY_PAGE", mode: "llm", level: "ultra_easy", speed: "fast", packed: true });

  const ttsTexts = await send({ action: "GET_SIMPLIFIED_TEXTS" });
  assert.strictEqual(ttsTexts.isSimplified, true);
  assert.deepStrictEqual(Array.from(ttsTexts.texts), ["Simple first paragraph.", "Simple second paragraph."]);

  await send({ action: "HIGHLIGHT_TTS_PARAGRAPH", index: 1 });
  assert.strictEqual(p1.classList.contains("readable-tts-active"), false);
  assert.strictEqual(p2.classList.contains("readable-tts-active"), true);

  await send({ action: "RESTORE_PAGE" });
  assert.strictEqual(p2.classList.contains("readable-tts-active"), false);
  const afterRestore = await send({ action: "GET_SIMPLIFIED_TEXTS" });
  assert.deepStrictEqual(Array.from(afterRestore.texts), []);

  // Empty simplified element must not fall back to data-readable-simplified="true"
  const pEmpty = makeNode("p", { id: "pEmpty" });
  pEmpty.appendChild(makeNode("#TEXT", { nodeType: 3, text: "Third complicated paragraph with enough words to be eligible for simplification in the content script." }));
  art.appendChild(pEmpty);
  await send({ action: "SIMPLIFY_PAGE", mode: "llm", level: "ultra_easy", speed: "fast", packed: true });
  pEmpty.textContent = "";
  pEmpty.innerHTML = "";
  const textsWithEmpty = await send({ action: "GET_SIMPLIFIED_TEXTS" });
  assert.ok(!textsWithEmpty.texts.includes("true"), "Must not speak literal 'true' attribute");
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, content_js_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node content TTS feed VM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )

    def test_popup_tts_ui_vm(self):
        """Node VM test for popup.js TTS UI wiring, source switching, scratchpad clear, speed slider throttling, and voice selection."""
        if not shutil.which("node"):
            self.skipTest("node is not installed")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        popup_js_path = os.path.join(repo_root, "chrome-extension", "popup.js")

        node_script = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

const popupCode = fs.readFileSync(process.argv[1], "utf8");

function makeEl(id, tag = "div", attrs = {}) {
  const classes = new Set();
  const listeners = {};
  const el = {
    id,
    tagName: tag.toUpperCase(),
    attrs: { ...attrs },
    style: {},
    value: "",
    checked: false,
    disabled: false,
    textContent: "",
    _innerHtml: "",
    children: [],
    get innerHTML() { return this._innerHtml; },
    set innerHTML(v) { this._innerHtml = String(v); if (!v) this.children = []; },
    appendChild(ch) { this.children.push(ch); return ch; },
    setAttribute(k, v) { this.attrs[k] = String(v); },
    getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; },
    addEventListener(type, fn) {
      if (!listeners[type]) listeners[type] = [];
      listeners[type].push(fn);
    },
    trigger(type) {
      (listeners[type] || []).forEach((fn) => fn({ target: this, preventDefault: () => {} }));
    },
    click() { this.trigger("click"); },
    focus() {},
    classList: {
      add: (...c) => c.forEach((x) => classes.add(x)),
      remove: (...c) => c.forEach((x) => classes.delete(x)),
      contains: (c) => classes.has(c),
      toggle: (c, force) => {
        const on = force !== undefined ? !!force : !classes.has(c);
        if (on) classes.add(c); else classes.delete(c);
        return on;
      },
    },
  };
  return el;
}

const byId = {};
const ids = [
  "tab-btn-page", "tab-btn-scratchpad", "tab-btn-appearance", "tab-btn-tts",
  "tab-page", "tab-scratchpad", "tab-appearance", "tab-tts",
  "tts-source-page", "tts-source-scratchpad", "tts-status-badge", "tts-status-title", "tts-status-preview",
  "btn-tts-prev", "btn-tts-play-pause", "tts-play-icon", "tts-play-label",
  "btn-tts-stop", "btn-tts-next", "tts-speed-slider", "tts-speed-val", "tts-voice-select",
  "api-status-badge", "api-status-text", "link-benchmark", "mode-select", "toggle-highlight",
  "btn-toggle-simplification", "btn-text", "btn-icon", "progress-container", "progress-bar-fill",
  "progress-status-text", "progress-percentage", "progress-detail", "status-container",
  "status-spinner", "status-message", "stat-engine-badge", "impact-summary-banner", "impact-summary-text",
  "stat-processed", "stat-changed", "stat-unchanged", "stat-skipped", "stat-kept", "stat-fallback",
  "scratchpad-input", "scratchpad-char-count", "btn-clear-scratchpad", "btn-paste-selection",
  "scratchpad-mode-select", "btn-scratchpad-simplify", "scratchpad-status", "scratchpad-spinner",
  "scratchpad-status-text", "scratchpad-output-card", "btn-copy-simplified", "copy-icon", "copy-label",
  "output-simplified-panel", "output-simplified-text", "output-original-text",
  "appearance-font", "appearance-font-size", "appearance-font-size-val", "btn-auto-font-size",
  "appearance-line-height", "appearance-line-height-val", "btn-auto-line-height",
  "appearance-text-color", "appearance-text-color-val", "btn-auto-text-color",
  "appearance-bg-color", "appearance-bg-color-val", "btn-auto-bg-color",
  "appearance-preview", "btn-reset-appearance"
];
ids.forEach((id) => { byId[id] = makeEl(id); });
byId["tts-speed-slider"].value = "1";
byId["mode-select"].value = "llm";
byId["scratchpad-mode-select"].value = "llm";

const pill15 = makeEl("pill-15", "button", { "data-rate": "1.5" });
const pills = [pill15];

const docListeners = {};
const storageState = {
  readable_tts: { rate: 1.2, voiceName: "Samantha", source: "page" },
  scratchpad_input: "Old complex text",
  scratchpad_output: { simplified_text: "Old simplified text", changed: true },
};
const runtimeMessages = [];
let runtimeOnMessage = null;
let bgPlaying = false;
let bgPaused = false;

const ctx = {
  console, setTimeout, clearTimeout, Promise, Set, Map, Uint16Array, Array, Error, Number, parseInt, parseFloat, JSON, String, Math,
  AbortController: class { abort() {} },
  document: {
    getElementById: (id) => byId[id] || null,
    querySelectorAll: (sel) => (sel === ".tts-speed-pill" ? pills : []),
    createElement: (tag) => makeEl("", tag),
    addEventListener: (type, fn) => {
      if (!docListeners[type]) docListeners[type] = [];
      docListeners[type].push(fn);
    },
  },
  chrome: {
    storage: {
      local: {
        get: (keys, cb) => cb({ ...storageState }),
        set: (obj) => Object.assign(storageState, obj),
        remove: (keys) => keys.forEach((k) => delete storageState[k]),
      },
    },
    tabs: {
      query: async () => [{ id: 99 }],
      sendMessage: async (_tabId, msg) => {
        if (msg.action === "GET_STATUS") return { isSimplified: true, isBatching: false };
        if (msg.action === "GET_SIMPLIFIED_TEXTS") return { texts: ["Simplified page para 1.", "Simplified page para 2."] };
        return {};
      },
      create: () => {},
    },
    runtime: {
      onMessage: { addListener: (fn) => { runtimeOnMessage = fn; } },
      sendMessage: async (msg) => {
        runtimeMessages.push(msg);
        if (msg.action === "TTS_GET_VOICES") {
          return { voices: [{ voiceName: "Samantha", lang: "en-US" }, { voiceName: "Daniel", lang: "en-GB" }] };
        }
        if (msg.action === "TTS_GET_STATE") {
          return { state: { isPlaying: false, isPaused: false, currentIndex: 0, totalItems: 0, rate: 1.0, voiceName: "", source: "page", currentText: "", lastError: "" } };
        }
        if (msg.action === "TTS_PLAY") {
          bgPlaying = true; bgPaused = false;
          return { state: { isPlaying: true, isPaused: false, currentIndex: 0, totalItems: msg.items.length, rate: msg.rate, voiceName: msg.voiceName, source: msg.source, currentText: msg.items[0], lastError: "" } };
        }
        if (msg.action === "TTS_PAUSE") {
          bgPlaying = false; bgPaused = true;
          return { state: { isPlaying: false, isPaused: true, currentIndex: 0, totalItems: 2, rate: 1.2, voiceName: "Samantha", source: "page", currentText: "Simplified page para 1.", lastError: "" } };
        }
        if (msg.action === "TTS_STOP") {
          bgPlaying = false; bgPaused = false;
          return { state: { isPlaying: false, isPaused: false, currentIndex: 0, totalItems: 0, rate: 1.2, voiceName: "Samantha", source: "page", currentText: "", lastError: "" } };
        }
        if (msg.action === "TTS_SET_RATE") {
          return { state: { isPlaying: bgPlaying, isPaused: bgPaused, currentIndex: 0, totalItems: 2, rate: msg.rate, voiceName: "Samantha", source: "page", currentText: "Simplified page para 1.", lastError: "" } };
        }
        if (msg.action === "TTS_SET_VOICE") {
          return { state: { isPlaying: bgPlaying, isPaused: bgPaused, currentIndex: 0, totalItems: 2, rate: 1.5, voiceName: msg.voiceName, source: "page", currentText: "Simplified page para 1.", lastError: "" } };
        }
        return {};
      },
    },
  },
  fetch: async () => ({ ok: true, json: async () => ({ status: "ok" }) }),
};

vm.runInNewContext(popupCode, ctx);

(async () => {
  await Promise.all((docListeners.DOMContentLoaded || []).map((fn) => fn()));

  // Voices loaded & stored rate/voice applied
  assert.strictEqual(byId["tts-speed-val"].textContent, "1.2x");
  assert.strictEqual(byId["tts-voice-select"].children.length, 3); // System Default + 2 voices
  assert.strictEqual(byId["tts-voice-select"].value, "Samantha");

  // Play page source -> Pause -> Switch to scratchpad must stop old paused session
  byId["btn-tts-play-pause"].click();
  await new Promise((r) => setTimeout(r, 15));
  const playMsg = runtimeMessages.find((m) => m.action === "TTS_PLAY");
  assert.ok(playMsg);
  assert.deepStrictEqual(Array.from(playMsg.items), ["Simplified page para 1.", "Simplified page para 2."]);
  assert.strictEqual(byId["tts-status-badge"].textContent, "Speaking");

  byId["btn-tts-play-pause"].click();
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(byId["tts-status-badge"].textContent, "Paused");

  byId["tts-source-scratchpad"].click();
  await new Promise((r) => setTimeout(r, 15));
  assert.ok(runtimeMessages.some((m) => m.action === "TTS_STOP"), "Switching source while paused must send TTS_STOP");
  assert.strictEqual(byId["tts-status-badge"].textContent, "Idle");

  // Clear scratchpad must clear currentSimplifiedResult so Speech doesn't read cleared text
  byId["btn-clear-scratchpad"].click();
  byId["btn-tts-play-pause"].click();
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(byId["tts-status-title"].textContent, "Nothing to read yet");

  // Speed pill & voice change
  pill15.click();
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(byId["tts-speed-val"].textContent, "1.5x");
  assert.strictEqual(storageState.readable_tts.rate, 1.5);

  byId["tts-voice-select"].value = "Daniel";
  byId["tts-voice-select"].trigger("change");
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(storageState.readable_tts.voiceName, "Daniel");

  // Live TTS_STATE_CHANGED broadcast updates UI
  runtimeOnMessage({
    action: "TTS_STATE_CHANGED",
    state: { isPlaying: true, isPaused: false, currentIndex: 1, totalItems: 2, rate: 1.5, voiceName: "Daniel", currentText: "Second paragraph." }
  });
  assert.strictEqual(byId["tts-status-title"].textContent, "Reading paragraph 2 of 2");
  assert.strictEqual(byId["tts-status-preview"].textContent, "Second paragraph.");
})();
"""
        proc = subprocess.run(
            ["node", "-e", node_script, popup_js_path],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(
            proc.returncode,
            0,
            f"Node popup TTS UI VM test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
