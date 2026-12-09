"""Verify the packaged knowledge provider through DeerFlow's extension loader."""

from types import SimpleNamespace

import pytest

from deerflow.knowledge.providers import GENERIC_KNOWLEDGE_TOOL, search_provider


def provider_config(name):
    tool = SimpleNamespace(use=GENERIC_KNOWLEDGE_TOOL, model_extra={"provider": name})
    return SimpleNamespace(
        knowledge_base=SimpleNamespace(enabled=True, scope_selection_enabled=True),
        get_tool_config=lambda _: tool,
    )


@pytest.mark.asyncio
async def test_packaged_provider_catalog_scope_and_sources():
    from deerflow.extensions import load_extensions
    from deerflow.extensions.loader import ExtensionSpec
    from deerflow.knowledge import KnowledgeRequestContext, format_result, sources_from_messages
    from deerflow.knowledge.providers import resolve_knowledge_provider

    loaded, diagnostics = load_extensions([ExtensionSpec(use="deerflow_extension_knowledge:install")])
    assert diagnostics == []
    provider = resolve_knowledge_provider(provider_config("synthetic-example"), extensions=loaded)
    context = KnowledgeRequestContext(user_id="alice", agent_name="lead_agent")
    catalog = await provider.catalog(context=context, page=1, page_size=20, search="")
    dataset = catalog.items[0]
    documents = await provider.documents(dataset.id, context=context, page=1, page_size=20, search="")
    scope = {"version": 1, "mode": "selected", "dataset_ids": [dataset.id], "document_filters": [{"dataset_id": dataset.id, "document_ids": [documents.items[0].id]}]}
    result = await search_provider(provider, "Cedar", scope=scope, user_id="alice", agent_name="lead_agent")
    content, artifact = format_result(result)
    sources = sources_from_messages([{"type": "tool", "content": content, "artifact": artifact}])
    assert len(sources) == 1 and sources[0].provider == "synthetic-example"
    assert sources[0].page is None and sources[0].url is None
    with pytest.raises(PermissionError):
        await search_provider(provider, "Cedar", scope={"version": 1, "mode": "selected", "dataset_ids": ["missing"]}, user_id="alice", agent_name="lead_agent")
