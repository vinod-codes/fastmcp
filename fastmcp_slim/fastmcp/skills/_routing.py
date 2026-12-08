"""How Skills discovery checks a manifest file against the server's reads."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from typing import TYPE_CHECKING

import anyio
import mcp_types

from fastmcp.exceptions import AuthorizationError
from fastmcp.server.context import Context
from fastmcp.server.dependencies import get_context
from fastmcp.server.middleware.middleware import MiddlewareContext
from fastmcp.utilities.versions import version_sort_key

if TYPE_CHECKING:
    from fastmcp.resources.base import Resource
    from fastmcp.resources.template import ResourceTemplate
    from fastmcp.server.server import FastMCP


async def _resolve_read(
    server: FastMCP, uri: str
) -> Resource | ResourceTemplate | None:
    """Return the component a read of `uri` would use, without reading it."""
    resource, exists = await server._lookup_resource(uri)
    if resource is not None or exists:
        # A hidden concrete resource blocks the template, as in reads.
        return resource
    return await server.get_resource_template(uri)


async def _may_read(server: FastMCP, uri: str) -> bool:
    try:
        await server._check_resource_access(uri)
    except AuthorizationError:
        return False
    return True


async def _served_resources(server: FastMCP) -> Mapping[str, Resource | None]:
    """The resources a read could serve, keyed by URI, from one list call.

    Built once per request and shared by every Skills source in it, so
    `skills/list` stops re-resolving each skill file through the full read
    path. A URI maps to the resource a read would return, or to `None` when
    a resource a read cannot serve wins the URI and blocks the file listed
    beneath it. A URI absent from the map is unanswered: the caller falls
    back to resolving the read itself.
    """
    context = None
    with suppress(RuntimeError):
        context = get_context()
    if context is None:
        return await _scan_resources(server)
    # Concurrent lookups in one request wait on the same lock, so the scan
    # runs once and every caller sees the same result.
    key = f"_fastmcp_skill_resources:{id(server)}"
    lock = context._request_state.setdefault(f"{key}:lock", anyio.Lock())
    async with lock:
        if key not in context._request_state:
            context._request_state[key] = await _scan_resources(server)
        return context._request_state[key]


async def _scan_resources(server: FastMCP) -> dict[str, Resource | None]:
    resources: dict[str, Resource | None] = {}
    for resource in await server.list_resources(run_middleware=False):
        uri = str(resource.uri)
        current = resources.get(uri)
        if current is None or version_sort_key(resource) > version_sort_key(current):
            resources[uri] = resource
    # `list_resources` drops disabled and unauthorized resources, so a hidden
    # resource shadowing a skill file never appears above — but a read of the
    # URI still stops at it instead of falling through to the skill file.
    # Mark those URIs so the skill is not advertised.
    for uri in await _hidden_resource_uris(server, resources):
        resources[uri] = None
    return resources


async def _hidden_resource_uris(
    server: FastMCP, listed: Mapping[str, Resource | None]
) -> set[str]:
    """URIs whose read winner is a resource the listing hides.

    The provider catalog behind `list_resources` still holds disabled and
    unauthorized resources, and the winner a read would return there — the
    highest version, with the first provider winning ties — is the one
    `_lookup_resource` stops at. When that winner is disabled or
    unauthorized, the listed resource beneath it is unreachable: reads do
    not fall back to another unversioned plain-provider resource, and a
    mounted server's twin is not the skill file either. Skill files carry
    no version, so no lower version can stand in for the hidden winner.
    """
    from fastmcp.server.providers.base import Provider
    from fastmcp.server.server import _component_auth_allows
    from fastmcp.server.transforms.visibility import (
        apply_session_transforms,
        is_enabled,
    )

    # The base `list_resources` applies the server's transforms but, unlike
    # `FastMCP.list_resources`, does not filter by enabled or component auth.
    winners: dict[str, Resource] = {}
    for resource in await Provider.list_resources(server):
        uri = str(resource.uri)
        if uri not in listed:
            continue
        current = winners.get(uri)
        if current is None or version_sort_key(resource) > version_sort_key(current):
            winners[uri] = resource
    hidden: set[str] = set()
    for winner in await apply_session_transforms(list(winners.values())):
        if not is_enabled(winner) or not await _component_auth_allows(winner):
            hidden.add(str(winner.uri))
    return hidden


async def _may_read_resolved(server: FastMCP, uri: str) -> bool:
    """Like `_may_read`, for a URI already known to resolve to a resource.

    A concrete resource at `uri` makes the canonical URI `uri` itself, so
    the lookup `_check_resource_access` would repeat to prove that is
    skipped and only the middleware access check runs.
    """
    try:
        async with Context(fastmcp=server) as ctx:
            context = MiddlewareContext(
                message=mcp_types.ReadResourceRequestParams(uri=uri),
                method="resources/read",
                fastmcp_context=ctx,
            )
            for middleware in server.middleware:
                await middleware.check_resource_access(context)
    except AuthorizationError:
        return False
    return True
