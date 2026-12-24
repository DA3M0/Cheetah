#!/bin/sh
# The one-way docs → wiki mirror. The wiki is a VIEW, never a second
# authoring surface: the source of truth stays in the repository (the PR
# discipline keeps it maintained), this script only re-renders it.
#
# - README.md becomes the wiki's Home page;
# - every docs/*.md lands under its own basename (the cross-links
#   survive: the relative .md links rewrite to the wiki page names);
# - _Sidebar.md generates the page index (the wiki's navigation);
# - the private planning ledger never appears — it is gitignored and
#   never reaches the checkout this script runs from.
set -eu

# THE ENUMERATION RULE: git ls-files only — the TRACKED files, so a
# gitignored file (the private planning ledger) is structurally excluded
# even in a local run. The first local sync leaked it through the
# docs/*.md glob; this is the permanent fix.
PAGES=$(git ls-files 'docs/*.md')
[ -n "$PAGES" ] || { echo "no tracked docs found (run from the repo root)"; exit 1; }

# Home = the welcome page from the committed template (stamped with the
# sync source); the README syncs as its own page.
cp .github/wiki-home.md wiki/Home.md
printf '\n<!-- synced from the repository at %s -->\n' "${SYNC_SHA:-local}" >> wiki/Home.md
cp README.md wiki/README.md
for f in $PAGES; do
    cp "$f" "wiki/$(basename "$f")"
done

cd wiki
# The relative .md links → the wiki page names (strip any path prefix
# and the .md suffix; the page names ARE the file basenames).
for f in *.md; do
    sed -i 's#](\([^()]*\)/\([^()/]*\)\.md)#](\2)#g; s#](\([^()/]*\)\.md)#](\1)#g' "$f"
done

# The sidebar: the documentation index (the tracked pages only).
{
    echo "**Cheetah documentation** — synced from the repository"
    echo
    echo "- [Home](Home)"
    for f in $PAGES; do
        base=$(basename "$f" .md)
        echo "- [${base}](${base})"
    done
} > _Sidebar.md
