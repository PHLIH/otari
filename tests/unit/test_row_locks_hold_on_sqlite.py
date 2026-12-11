"""Gate on the SQLite half of every row lock under ``src/gateway``.

SQLite has no row locks, and its driver opens no transaction for a bare ``SELECT``, so
``FOR UPDATE`` and ``FOR NO KEY UPDATE`` compile to nothing there. The engine's one write lock
serializes the write halves of two transactions and arrives after each caller has already
decided from a stale read. A lock whose write comes after its own locking read therefore
leaves the decision between them unguarded on the engine a deployment gets by default,
whatever its docstring says.

Nothing else reaches this. The locks were swept once by reading the docstrings that mention
SQLite, and that method has a ceiling: most of the locks that hold nothing name neither
engine, so no amount of reading finds them. Three shipped as no-ops while their docstrings
said the single writer made them unnecessary.

``HOLDS_NOTHING_ON_SQLITE`` classifies every one that remains. It only shrinks. An unlisted
lock that holds nothing fails, so another cannot arrive unnoticed, and a listed lock that
starts holding fails until its entry goes, so what is left is recorded rather than assumed.
Growing the list is one visible line in a diff, which is where a reviewer decides whether
another one is acceptable.

The rule is whether the first thing a body does to the database on SQLite is a write. Four
weaker readings of it each credit a lock that holds nothing, and ``test_the_rule_is_not_fooled``
holds one case against each. A write somewhere in the body proves nothing, because
``BatchRepository.take_hold`` selects a hold for update, returns early when it is already
cleared, and only then clears it, so on SQLite both callers read the same live hold and both
clear it. A statement is not a write where it is built, because ``delete(Model)`` is an
expression until a session executes it and ``add`` stages an object until a session flushes it.
A write a PostgreSQL branch guards does not run on SQLite, and neither does a read under such a
branch, so the two are excluded together. A plain read counts as much as a locking one, because
the caller decides from whatever it read.

The burden of proof is on the lock. Anything the scan cannot read, such as a statement in raw
SQL, counts as a read and leaves the lock classified as holding nothing. Over-reporting a hole
costs one manifest line that review can settle, and under-reporting one is the defect this gate
exists to catch.

The scope is every function, not the methods of a class. Three row locks are module-level
helpers, and one of those says in its own docstring that it is "what serializes a user's
deletion against anything granting that user access".

NOTE: A listed entry says the lock holds nothing on SQLite. It does not say the race it leaves
is reachable. That needs a measurement per site, on an engine configured as the deployment's
own is.

NOTE: An entry can be a false hole, because the burden of proof is on the lock and this reads
one function at a time. A body whose write goes through a helper of its own, or whose dialect
check is spelled against SQLite rather than for PostgreSQL, is listed although it holds. Read
the body before an entry is believed, and remove one that is wrong rather than recording it.
"""

from __future__ import annotations

import ast
import textwrap
from collections import Counter
from pathlib import Path

GATEWAY = Path(__file__).resolve().parents[2] / "src" / "gateway"

# SQLAlchemy's DML constructors, as the bare names a statement is built from.
DML_CONSTRUCTORS = frozenset({"delete", "insert", "update"})

# The dialect-specific insert constructors, which an upsert picks between and binds to a name.
# They count as a bare reference as well as a call, so the answer does not turn on what that
# name is.
DML_CONSTRUCTOR_ALIASES = frozenset({"postgresql_insert", "sqlite_insert"})

# The session calls that read. ``execute`` is both, and its argument says which.
SESSION_READS = frozenset({"get", "refresh", "scalar", "scalars", "stream", "stream_scalars"})

HOLDS_NOTHING_ON_SQLITE = frozenset(
    {
        "repositories/api_keys/api_key_repository.py::ApiKeyRepository.reload_locked",
        "repositories/budgets/reservation_repository.py::ReservationRepository.lock_active",
        "repositories/budgets/scoped_budget_repository.py::ScopedBudgetRepository.lock",
        "repositories/identity/personal_access_token_repository.py::PersonalAccessTokenRepository.find_by_refresh_hash_locked",
        "repositories/inference/batch_repository.py::BatchRepository.take_hold",
        "repositories/inference/video_job_repository.py::VideoJobRepository.take_hold",
        "repositories/organizations/bootstrap_marker_repository.py::BootstrapMarkerRepository.move",
        "repositories/organizations/organization_invitation_repository.py::OrganizationInvitationRepository.delete_expired_before",
        "repositories/organizations/organization_invitation_repository.py::OrganizationInvitationRepository.get_by_token_hash",
        "repositories/providers/hosted_provider_repository.py::HostedProviderModelRepository.list_all_for_provider",
        "repositories/routing/subagent_decision_repository.py::SubagentDecisionRepository.get_for_caller",
        "repositories/tenancy/invitation_repository.py::InvitationRepository.lock_live_pending_for_user",
        "repositories/tenancy/organization_guardrail_definition_repository.py::OrganizationGuardrailDefinitionRepository.get_in_organization",
        "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.active_role",
        "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.active_with_roles",
        "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.get_first_active_for_user",
        "repositories/tenancy/organization_member_repository.py::OrganizationMemberRepository.lock_for_users",
        "repositories/tenancy/organization_repository.py::OrganizationRepository.lock",
        "repositories/tenancy/organization_repository.py::OrganizationRepository.lock_settings",
        "repositories/tenancy/user_repository.py::UserRepository.get_locked",
        "repositories/tenancy/workspace_repository.py::WorkspaceMemberRepository.get_active_pairs",
        "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock",
        "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock_in_organization",
        "repositories/tenancy/workspace_repository.py::WorkspaceRepository.lock_in_organizations_for_no_key_update",
        "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.find",
        "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.pending_at_url",
        "repositories/tools/mcp_server_request_repository.py::McpServerRequestRepository.pending_for_server",
        "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.every_for_server",
        "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.find",
        "repositories/tools/mcp_user_connection_repository.py::McpUserConnectionRepository.find_shared",
        "repositories/tools/search_tool_repository.py::SearchToolRepository.get_for_update",
        "repositories/tools/workspace_mcp_server_repository.py::WorkspaceMcpServerRepository.copies_in_organization",
        "repositories/tools/workspace_mcp_server_repository.py::WorkspaceMcpServerRepository.find",
        "repositories/traces/barrier_repository.py::UserBarrierRepository.forget_erased_before",
        "repositories/users_repository.py::UserAccessRepository.ensure_app_key_owner",
        "repositories/users_repository.py::UserAccessRepository.lock_with_end_users",
        "repositories/users_repository.py::get_active_user",
        "repositories/users_repository.py::lock_live_users",
        "services/pricing_refresh_service.py::_lock_pending",
        "services/tenancy/organization_guardrail_service.py::OrganizationGuardrailService.update_guardrail",
        "services/tenancy/workspace_activation_service.py::WorkspaceActivationService._key_for",
        "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.add_grants",
        "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.delete_server",
        "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.promote",
        "services/tenancy/workspace_mcp_server_service.py::WorkspaceMcpServerService.update_server",
    }
)


def _postgresql_branch(node: ast.If) -> list[ast.stmt]:
    """The statements of this conditional that PostgreSQL alone runs, so SQLite runs none of them.

    Read as the comparison it is rather than as text, so a condition that merely mentions the
    engine does not count as asking for it. Both spellings count, because asking for the engine
    and asking for anything but the engine put the PostgreSQL statements on opposite branches.
    """
    for inner in ast.walk(node.test):
        if not isinstance(inner, ast.Compare):
            continue
        asked, answer = inner.left, inner.comparators[0]
        if not isinstance(asked, ast.Call) or not isinstance(asked.func, ast.Name):
            continue
        if asked.func.id != "dialect_name" or not isinstance(answer, ast.Constant):
            continue
        if answer.value != "postgresql":
            continue
        if isinstance(inner.ops[0], ast.Eq):
            return node.body
        if isinstance(inner.ops[0], ast.NotEq):
            return node.orelse
    return []


def _guarded_by_postgresql(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[int]:
    """Every node of this body that PostgreSQL alone reaches, by identity."""
    return {
        id(inner)
        for node in ast.walk(fn)
        if isinstance(node, ast.If)
        for statement in _postgresql_branch(node)
        for inner in ast.walk(statement)
    }


def _is_a_locking_read(node: ast.Call) -> bool:
    """Whether this call asks for a row lock, by either spelling SQLAlchemy offers for it."""
    if isinstance(node.func, ast.Attribute) and node.func.attr == "with_for_update":
        return True
    return any(keyword.arg == "with_for_update" for keyword in node.keywords)


def _dml_carriers(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Each local name proved to carry a DML statement, which an execute below reads as a write.

    A statement is often built into a name and executed on a later line, so the name has to be
    followed to read that execute as a write. Only a name this body binds exactly once is
    proved. One bound twice carries whatever the path that ran bound to it, which this cannot
    tell, so it is left out and its execute reads as a read. That one rule covers a name bound
    once per branch of a dialect check and a name rebound after it is executed, because binding
    a name on only one branch, or below the line that reads it, raises rather than runs.

    A binding is often a link in a chain, because an upsert binds the dialect's constructor to
    one name and the statement it builds to another, so this reads to a fixed point rather than
    once.
    """
    assignments: list[tuple[list[str], ast.expr]] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        assignments.append(([t.id for t in targets if isinstance(t, ast.Name)], value))

    bound_once = {name for name, count in Counter(n for names, _ in assignments for n in names).items() if count == 1}
    carriers: set[str] = set()
    while True:
        found = {
            name
            for names, value in assignments
            for name in names
            if name in bound_once and _builds_dml(value, carriers)
        }
        if found <= carriers:
            return carriers
        carriers |= found


def _builds_dml(argument: ast.expr, carriers: set[str]) -> bool:
    """Whether this argument to ``execute`` is a DML statement, built here or carried by a name."""
    for node in ast.walk(argument):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in DML_CONSTRUCTORS or node.func.id in DML_CONSTRUCTOR_ALIASES:
                return True
        if isinstance(node, ast.Name) and (node.id in carriers or node.id in DML_CONSTRUCTOR_ALIASES):
            return True
    return False


def _reaches_the_database(node: ast.Call, carriers: set[str]) -> str | None:
    """Whether this call reaches the database, and as a write that holds SQLite's lock or a read.

    Only an executed DML statement is a write. ``delete(Model)`` is an expression until a
    session executes it, ``add`` stages an object until a session flushes it, and a ``flush``
    sends whatever is pending, which may be nothing. A ``commit`` is neither, and is reported as
    itself, because it ends the transaction and gives the lock back.
    """
    if not isinstance(node.func, ast.Attribute):
        return None
    if node.func.attr == "execute":
        return "write" if node.args and _builds_dml(node.args[0], carriers) else "read"
    if node.func.attr == "commit":
        return "commit"
    return "read" if node.func.attr in SESSION_READS else None


def _holds_on_sqlite(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether this body takes SQLite's write lock before its first read and still holds it.

    The burden of proof is on the lock. A body is credited only where the write is proved to
    come first, so anything this cannot read, such as a statement in raw SQL, counts as a read
    and leaves the lock classified as holding nothing. A ``commit`` before the body's last
    database call gives the lock back, so the hold does not cover what follows and the body is
    not credited. Over-reporting a hole costs one manifest line, and under-reporting one is the
    defect this gate exists to catch.
    """
    guarded = _guarded_by_postgresql(fn)
    carriers = _dml_carriers(fn)
    reached = sorted(
        (node.lineno, node.col_offset, kind)
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and id(node) not in guarded
        and (kind := _reaches_the_database(node, carriers)) is not None
    )
    if not reached or reached[0][2] != "write":
        return False
    kinds = [kind for _line, _column, kind in reached]
    return "commit" not in kinds[:-1]


def _row_locks() -> dict[str, bool]:
    """Every row lock under the gateway, against whether it holds anything on SQLite."""
    found: dict[str, bool] = {}
    for path in sorted(GATEWAY.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        holders = {
            id(fn): holder.name for holder in ast.walk(tree) if isinstance(holder, ast.ClassDef) for fn in holder.body
        }
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if not any(isinstance(node, ast.Call) and _is_a_locking_read(node) for node in ast.walk(fn)):
                continue
            holder = holders.get(id(fn))
            name = f"{holder}.{fn.name}" if holder else fn.name
            found[f"{path.relative_to(GATEWAY)}::{name}"] = _holds_on_sqlite(fn)
    return found


# One body per weaker reading of the rule, against the shape that reading would credit. Each
# takes a row lock and holds nothing on SQLite, so a rule that credits any of them understates
# the count by however many real locks share that shape.
FOOLS_A_WEAKER_RULE = {
    "a statement built before the read and executed after it": """
        async def lock(self, key):
            statement = delete(Model).where(false())
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            await self.db.execute(statement)
            return row
    """,
    "an object staged before the read and never flushed": """
        async def lock(self, key):
            self.db.add(Model(id=key))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a write that only the PostgreSQL branch issues": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(update(Model).values(id=Model.id))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a plain read the caller decides from, with the write last": """
        async def take_hold(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(select(Model).with_for_update())
            row = (await self.db.execute(select(Model))).scalar_one()
            if row.held is None:
                return None
            await self.db.execute(update(Model).values(held=None))
            return row
    """,
    "a name executed as a read and bound to a statement afterwards": """
        async def lock(self, key):
            statement = select(Model).with_for_update()
            row = (await self.db.execute(statement)).scalar_one()
            statement = update(Model).values(held=None)
            await self.db.execute(statement)
            return row
    """,
    "a name bound to a statement on one branch and to a read on the other": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                statement = delete(Model).where(false())
            else:
                statement = select(Model).with_for_update()
            return (await self.db.execute(statement)).scalar_one()
    """,
    "a dialect check written the other way round, with the write in the else": """
        async def lock(self, key):
            if dialect_name(self.db) != "postgresql":
                pass
            else:
                await self.db.execute(update(Model).values(id=Model.id))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a flush with nothing staged for it to send": """
        async def lock(self, key):
            await self.db.flush()
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a commit, which ends the transaction and gives the lock back": """
        async def lock(self, key):
            await self.db.commit()
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a hold taken first, then given back by a commit, then decided from": """
        async def take_hold(self, key):
            await self.db.execute(delete(Model).where(false()))
            row = (await self.db.execute(select(Model).with_for_update())).scalar_one()
            await self.db.commit()
            again = (await self.db.execute(select(Model))).scalar_one()
            if again.held is None:
                return None
            await self.db.execute(update(Model).values(held=None))
            return again
    """,
}

# The shapes the sweep ships, so a rule strict enough to refuse everything above is not
# credited for refusing these too. The second is the one that needs a name followed.
HOLDS_ON_SQLITE = {
    "the write in the branch SQLite takes": """
        async def lock(self, key):
            if dialect_name(self.db) == "postgresql":
                await self.db.execute(select(Model).where(Model.id == key).with_for_update())
            else:
                await self.db.execute(delete(Model).where(false()))
    """,
    "an upsert built into a name once, executed before the locking read": """
        async def lock(self, keys):
            insert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
            statement = insert(Model).values([{"k": k} for k in keys])
            await self.db.execute(statement.on_conflict_do_nothing(index_elements=[Model.k]))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "the same upsert, under a local named anything else": """
        async def lock(self, keys):
            upsert = postgresql_insert if dialect_name(self.db) == "postgresql" else sqlite_insert
            statement = upsert(Model).values([{"k": k} for k in keys])
            await self.db.execute(statement.on_conflict_do_nothing(index_elements=[Model.k]))
            return (await self.db.execute(select(Model).with_for_update())).scalar_one()
    """,
    "a commit that ends the body, with nothing after it to be held": """
        async def lock(self, key):
            await self.db.execute(delete(Model).where(false()))
            await self.db.execute(select(Model).with_for_update())
            await self.db.commit()
    """,
}


def _classify(body: str) -> bool:
    """Read one synthetic body the way the scan reads a real one."""
    defined = ast.parse(textwrap.dedent(body)).body[0]
    assert isinstance(defined, ast.FunctionDef | ast.AsyncFunctionDef)
    return _holds_on_sqlite(defined)


def test_the_rule_is_not_fooled() -> None:
    """Each of these holds nothing on SQLite, and each is what one weaker rule would credit."""
    credited = sorted(shape for shape, body in FOOLS_A_WEAKER_RULE.items() if _classify(body))
    assert credited == [], (
        "The rule credited a lock that holds nothing on SQLite. Every real lock of the same "
        f"shape is now missing from the manifest and nothing fails: {credited}"
    )


def test_the_rule_still_credits_the_shapes_that_hold() -> None:
    """A rule that refused everything would pass the test above while reporting every lock a hole."""
    refused = sorted(shape for shape, body in HOLDS_ON_SQLITE.items() if not _classify(body))
    assert refused == [], f"these shapes take SQLite's write lock first and must be credited: {refused}"


def test_the_scan_reads_both_answers_out_of_the_source() -> None:
    """A scan that found nothing would pass every other test here without reading anything."""
    locks = _row_locks()
    assert len(locks) >= 50, f"the scan found {len(locks)} row locks, so it is not reading the source"
    # A lock whose write is in the branch SQLite takes, so the lock holds there.
    assert locks["repositories/tenancy/user_repository.py::UserRepository.lock"] is True
    # A lock that writes only after deciding from its own locking read, so it holds nothing.
    assert locks["repositories/inference/batch_repository.py::BatchRepository.take_hold"] is False
    # A lock that is a module-level helper rather than a method, which a narrower scan misses.
    assert locks["repositories/users_repository.py::lock_live_users"] is False


def test_no_row_lock_that_holds_nothing_on_sqlite_is_unclassified() -> None:
    """A new lock that holds nothing arrives with its own race, so it is classified or it fails."""
    unlisted = sorted(name for name, holds in _row_locks().items() if not holds and name not in HOLDS_NOTHING_ON_SQLITE)
    assert unlisted == [], (
        "These row locks hold nothing on SQLite, because no write of theirs comes before their "
        "own locking read. Issue the write first, or add each to HOLDS_NOTHING_ON_SQLITE and say "
        f"in review why it waits: {unlisted}"
    )


def test_no_entry_outlives_the_lock_it_names() -> None:
    """An entry whose lock now holds, or which names nothing, would otherwise excuse a future one."""
    locks = _row_locks()
    settled = sorted(name for name in HOLDS_NOTHING_ON_SQLITE if locks.get(name, True))
    assert settled == [], (
        "These entries name a row lock that now holds on SQLite, or that no longer exists. "
        f"Remove each one, so the list records what is left rather than what was: {settled}"
    )
