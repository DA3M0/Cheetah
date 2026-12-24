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

cp README.md wiki/Home.md
for f in docs/*.md; do
    cp "$f" "wiki/$(basename "$f")"
done

cd wiki
# The relative .md links → the wiki page names (strip any path prefix
# and the .md suffix; the page names ARE the file basenames).
for f in *.md; do
    sed -i 's#](\([^()]*\)/\([^()/]*\)\.md)#](\2)#g; s#](\([^()/]*\)\.md)#](\1)#g' "$f"
done

# The sidebar: the documentation index.
{
    echo "**Cheetah documentation** — synced from the repository"
    echo
    echo "- [Home](Home)"
    for f in ../docs/*.md; do
        base=$(basename "$f" .md)
        echo "- [${base}](${base})"
    done
} > _Sidebar.md
