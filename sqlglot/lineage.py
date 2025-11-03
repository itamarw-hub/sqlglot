from __future__ import annotations

import json
import logging
import typing as t
from dataclasses import dataclass, field

from sqlglot import Schema, exp, maybe_parse
from sqlglot.errors import SqlglotError
from sqlglot.optimizer import Scope, build_scope, find_all_in_scope, normalize_identifiers, qualify
from sqlglot.optimizer.scope import ScopeType

if t.TYPE_CHECKING:
    from sqlglot.dialects.dialect import DialectType

logger = logging.getLogger("sqlglot")


@dataclass(frozen=True)
class Node:
    name: str
    expression: exp.Expression
    source: exp.Expression
    downstream: t.List[Node] = field(default_factory=list)
    source_name: str = ""
    reference_node_name: str = ""

    def walk(self) -> t.Iterator[Node]:
        yield self

        for d in self.downstream:
            yield from d.walk()

    def to_html(self, dialect: DialectType = None, **opts) -> GraphHTML:
        nodes = {}
        edges = []

        for node in self.walk():
            if isinstance(node.expression, exp.Table):
                label = f"FROM {node.expression.this}"
                title = f"<pre>SELECT {node.name} FROM {node.expression.this}</pre>"
                group = 1
            else:
                label = node.expression.sql(pretty=True, dialect=dialect)
                source = node.source.transform(
                    lambda n: (
                        exp.Tag(this=n, prefix="<b>", postfix="</b>") if n is node.expression else n
                    ),
                    copy=False,
                ).sql(pretty=True, dialect=dialect)
                title = f"<pre>{source}</pre>"
                group = 0

            node_id = id(node)

            nodes[node_id] = {
                "id": node_id,
                "label": label,
                "title": title,
                "group": group,
            }

            for d in node.downstream:
                edges.append({"from": node_id, "to": id(d)})
        return GraphHTML(nodes, edges, **opts)


def lineage(
    column: str | exp.Column,
    sql: str | exp.Expression,
    schema: t.Optional[t.Dict | Schema] = None,
    sources: t.Optional[t.Mapping[str, str | exp.Query]] = None,
    dialect: DialectType = None,
    scope: t.Optional[Scope] = None,
    trim_selects: bool = True,
    copy: bool = True,
    **kwargs,
) -> Node:
    """Build the lineage graph for a column of a SQL query.

    Args:
        column: The column to build the lineage for.
        sql: The SQL string or expression.
        schema: The schema of tables.
        sources: A mapping of queries which will be used to continue building lineage.
        dialect: The dialect of input SQL.
        scope: A pre-created scope to use instead.
        trim_selects: Whether to clean up selects by trimming to only relevant columns.
        copy: Whether to copy the Expression arguments.
        **kwargs: Qualification optimizer kwargs.

    Returns:
        A lineage node.
    """

    expression = maybe_parse(sql, copy=copy, dialect=dialect)
    column = normalize_identifiers.normalize_identifiers(column, dialect=dialect).name

    if sources:
        expression = exp.expand(
            expression,
            {
                k: t.cast(exp.Query, maybe_parse(v, copy=copy, dialect=dialect))
                for k, v in sources.items()
            },
            dialect=dialect,
            copy=copy,
        )

    if not scope:
        expression = qualify.qualify(
            expression,
            dialect=dialect,
            schema=schema,
            **{"validate_qualify_columns": False, "identify": False, **kwargs},  # type: ignore
        )

        scope = build_scope(expression)

    if not scope:
        raise SqlglotError("Cannot build lineage, sql must be SELECT")

    struct_field_info = None
    if "." in column and isinstance(column, str):
        parts = column.split(".", 1)
        if len(parts) == 2:
            struct_alias, field_name = parts
            for select in scope.expression.selects:
                if select.alias_or_name == struct_alias:
                    if isinstance(select, exp.Alias) and isinstance(select.this, exp.Struct):
                        struct_field_info = (struct_alias, field_name, select)
                        break

    if not struct_field_info:
        if not any(select.alias_or_name == column for select in scope.expression.selects):
            raise SqlglotError(f"Cannot find column '{column}' in query.")

    return to_node(
        column, scope, dialect, trim_selects=trim_selects, struct_field_info=struct_field_info
    )


def to_node(
    column: str | int,
    scope: Scope,
    dialect: DialectType,
    scope_name: t.Optional[str] = None,
    upstream: t.Optional[Node] = None,
    source_name: t.Optional[str] = None,
    reference_node_name: t.Optional[str] = None,
    trim_selects: bool = True,
    struct_field_info: t.Optional[t.Tuple[str, str, exp.Expression]] = None,
) -> Node:
    # Find the specific select clause that is the source of the column we want.
    # This can either be a specific, named select or a generic `*` clause.
    if struct_field_info:
        struct_alias, field_name, struct_select = struct_field_info
        select = struct_select
        struct_expr = struct_select.this if isinstance(struct_select, exp.Alias) else struct_select

        field_expr = None
        if isinstance(struct_expr, exp.Struct):
            for expr in struct_expr.expressions:
                if isinstance(expr, exp.PropertyEQ):
                    if expr.this.name.lower() == field_name.lower():
                        field_expr = expr.expression
                        break

        if not field_expr:
            raise SqlglotError(f"Cannot find field '{field_name}' in struct '{struct_alias}'.")
    else:
        select = (
            scope.expression.selects[column]
            if isinstance(column, int)
            else next(
                (select for select in scope.expression.selects if select.alias_or_name == column),
                exp.Star() if scope.expression.is_star else scope.expression,
            )
        )
        field_expr = None

    if isinstance(scope.expression, exp.Subquery):
        for source in scope.subquery_scopes:
            return to_node(
                column,
                scope=source,
                dialect=dialect,
                upstream=upstream,
                source_name=source_name,
                reference_node_name=reference_node_name,
                trim_selects=trim_selects,
                struct_field_info=struct_field_info,
            )
    if isinstance(scope.expression, exp.SetOperation):
        name = type(scope.expression).__name__.upper()
        upstream = upstream or Node(name=name, source=scope.expression, expression=select)

        index = (
            column
            if isinstance(column, int)
            else next(
                (
                    i
                    for i, select in enumerate(scope.expression.selects)
                    if select.alias_or_name == column or select.is_star
                ),
                -1,  # mypy will not allow a None here, but a negative index should never be returned
            )
        )

        if index == -1:
            raise ValueError(f"Could not find {column} in {scope.expression}")

        for s in scope.union_scopes:
            to_node(
                index,
                scope=s,
                dialect=dialect,
                upstream=upstream,
                source_name=source_name,
                reference_node_name=reference_node_name,
                trim_selects=trim_selects,
                struct_field_info=None,
            )

        return upstream

    if trim_selects and isinstance(scope.expression, exp.Select):
        if struct_field_info and field_expr:
            struct_alias, field_name, struct_select = struct_field_info
            field_alias = exp.alias_(field_expr, f"{struct_alias}.{field_name}", copy=False)
            source = t.cast(exp.Expression, scope.expression.select(field_alias, append=False))
        else:
            source = t.cast(exp.Expression, scope.expression.select(select, append=False))
    else:
        source = scope.expression

    # Create the node for this step in the lineage chain, and attach it to the previous one.
    node = Node(
        name=f"{scope_name}.{column}" if scope_name else str(column),
        source=source,
        expression=select,
        source_name=source_name or "",
        reference_node_name=reference_node_name or "",
    )

    if upstream:
        upstream.downstream.append(node)

    subquery_scopes = {
        id(subquery_scope.expression): subquery_scope for subquery_scope in scope.subquery_scopes
    }

    for subquery in find_all_in_scope(select, exp.UNWRAPPED_QUERIES):
        subquery_scope = subquery_scopes.get(id(subquery))
        if not subquery_scope:
            logger.warning(f"Unknown subquery scope: {subquery.sql(dialect=dialect)}")
            continue

        for name in subquery.named_selects:
            to_node(
                name,
                scope=subquery_scope,
                dialect=dialect,
                upstream=node,
                trim_selects=trim_selects,
                struct_field_info=None,
            )

    # if the select is a star add all scope sources as downstreams
    if isinstance(select, exp.Star):
        for source in scope.sources.values():
            if isinstance(source, Scope):
                source = source.expression
            node.downstream.append(
                Node(name=select.sql(comments=False), source=source, expression=source)
            )

    # Find all columns that went into creating this one to list their lineage nodes.
    is_struct_field_context = bool(struct_field_info and field_expr)
    if struct_field_info and field_expr:
        source_columns = set(find_all_in_scope(field_expr, exp.Column))
    else:
        source_columns = set(find_all_in_scope(select, exp.Column))

        dots = list(find_all_in_scope(select, exp.Dot))
        dot_by_column = {}
        cols_with_dots = set()

        select_this = select.this if isinstance(select, exp.Alias) else select
        outermost_dot = select_this if isinstance(select_this, exp.Dot) else None

        for dot in dots:
            if (
                outermost_dot
                and dot is not outermost_dot
                and len(dot.parts) < len(outermost_dot.parts)
            ):
                continue

            if len(dot.parts) >= 2:
                dot_table = dot.parts[0].name if dot.parts else None
                dot_col = dot.parts[1].name if len(dot.parts) > 1 else None
                if dot_table and dot_col:
                    col = exp.Column(
                        this=exp.to_identifier(dot_col), table=exp.to_identifier(dot_table)
                    )
                    col_key = (col.table, col.name)
                    if len(dot.parts) >= 3:
                        dot_by_column[col_key] = (col, dot)
                        cols_with_dots.add(col_key)
                    else:
                        source_columns.add(col)

        for col, dot in dot_by_column.values():
            source_columns.add((col, dot))

        source_columns = {
            c
            for c in source_columns
            if not (isinstance(c, exp.Column) and (c.table, c.name) in cols_with_dots)
        }

    # If the source is a UDTF find columns used in the UDTF to generate the table
    if isinstance(source, exp.UDTF):
        source_columns |= set(source.find_all(exp.Column))
        derived_tables = [
            source.expression.parent
            for source in scope.sources.values()
            if isinstance(source, Scope) and source.is_derived_table
        ]
    else:
        derived_tables = scope.derived_tables

    source_names = {
        dt.alias: dt.comments[0].split()[1]
        for dt in derived_tables
        if dt.comments and dt.comments[0].startswith("source: ")
    }

    pivots = scope.pivots
    pivot = pivots[0] if len(pivots) == 1 and not pivots[0].unpivot else None
    if pivot:
        # For each aggregation function, the pivot creates a new column for each field in category
        # combined with the aggfunc. So the columns parsed have this order: cat_a_value_sum, cat_a,
        # b_value_sum, b. Because of this step wise manner the aggfunc 'sum(value) as value_sum'
        # belongs to the column indices 0, 2, and the aggfunc 'max(price)' without an alias belongs
        # to the column indices 1, 3. Here, only the columns used in the aggregations are of interest
        # in the lineage, so lookup the pivot column name by index and map that with the columns used
        # in the aggregation.
        #
        # Example: PIVOT (SUM(value) AS value_sum, MAX(price)) FOR category IN ('a' AS cat_a, 'b')
        pivot_columns = pivot.args["columns"]
        pivot_aggs_count = len(pivot.expressions)

        pivot_column_mapping = {}
        for i, agg in enumerate(pivot.expressions):
            agg_cols = list(agg.find_all(exp.Column))
            for col_index in range(i, len(pivot_columns), pivot_aggs_count):
                pivot_column_mapping[pivot_columns[col_index].name] = agg_cols

    for col_or_tuple in source_columns:
        if isinstance(col_or_tuple, tuple):
            c, dot = col_or_tuple
            is_dot = True
        else:
            c = col_or_tuple
            dot = None
            is_dot = False

        table = c.table
        source = scope.sources.get(table)

        if isinstance(source, Scope):
            reference_node_name = None
            if source.scope_type == ScopeType.DERIVED_TABLE and table not in source_names:
                reference_node_name = table
            elif source.scope_type == ScopeType.CTE:
                selected_node, _ = scope.selected_sources.get(table, (None, None))
                reference_node_name = selected_node.name if selected_node else None
            elif source.scope_type == ScopeType.UDTF and isinstance(source.expression, exp.Unnest):
                selected_node, _ = scope.selected_sources.get(table, (None, None))
                reference_node_name = selected_node.name if selected_node else None

            column_name = c.name
            cte_struct_field_info = None
            mapped_column = None
            mapped_column_table = None

            if source.scope_type == ScopeType.CTE:
                select_this = select.this if isinstance(select, exp.Alias) else select
                if isinstance(select_this, exp.Dot) and len(select_this.parts) >= 3:
                    dot_table = select_this.parts[0].name if select_this.parts else None
                    cte_struct_alias = (
                        select_this.parts[1].name if len(select_this.parts) > 1 else None
                    )
                    cte_field_name = (
                        select_this.parts[2].name if len(select_this.parts) > 2 else None
                    )

                    if dot_table == table and cte_struct_alias and cte_field_name:
                        for cte_select in source.expression.selects:
                            if cte_select.alias_or_name == cte_struct_alias:
                                if isinstance(cte_select, exp.Alias) and isinstance(
                                    cte_select.this, exp.Struct
                                ):
                                    struct_expr = cte_select.this
                                    for expr in struct_expr.expressions:
                                        if isinstance(expr, exp.PropertyEQ):
                                            if expr.this.name.lower() == cte_field_name.lower():
                                                field_col = expr.expression
                                                if isinstance(field_col, exp.Column):
                                                    mapped_column = field_col
                                                    mapped_column_table = field_col.table
                                                    break
                                    break
                elif "." in column_name:
                    parts = column_name.split(".", 1)
                    if len(parts) == 2:
                        struct_alias, field_name = parts
                        for cte_select in source.expression.selects:
                            if cte_select.alias_or_name == struct_alias:
                                if isinstance(cte_select, exp.Alias) and isinstance(
                                    cte_select.this, exp.Struct
                                ):
                                    struct_expr = cte_select.this
                                    for expr in struct_expr.expressions:
                                        if isinstance(expr, exp.PropertyEQ):
                                            if expr.this.name.lower() == field_name.lower():
                                                field_col = expr.expression
                                                if isinstance(field_col, exp.Column):
                                                    mapped_column = field_col
                                                    mapped_column_table = field_col.table
                                                    break
                                    break

            if source.scope_type == ScopeType.UDTF and isinstance(source.expression, exp.Unnest):
                if is_dot and dot and len(dot.parts) >= 3 and source.expression.expressions:
                    array_expr = source.expression.expressions[0]
                    if isinstance(array_expr, exp.Column):
                        array_table = array_expr.table
                        array_column = array_expr.name

                        field_parts = [part.name for part in dot.parts[2:]]
                        field_path = ".".join(field_parts)

                        full_path = f"{array_table}.{array_column}.{field_path}"

                        array_source_table = scope.sources.get(array_table)
                        if isinstance(array_source_table, exp.Table):
                            source_expr = t.cast(exp.Expression, array_source_table)
                        else:
                            source_expr = exp.Placeholder()

                        node.downstream.append(
                            Node(
                                name=full_path,
                                source=source_expr,
                                expression=source_expr,
                            )
                        )
                        continue

            if mapped_column:
                column_name = mapped_column.name
                if mapped_column_table:
                    mapped_source = source.sources.get(mapped_column_table)
                    if isinstance(mapped_source, Scope):
                        to_node(
                            column_name,
                            scope=mapped_source,
                            dialect=dialect,
                            scope_name=mapped_column_table,
                            upstream=node,
                            source_name=source_names.get(mapped_column_table) or source_name,
                            reference_node_name=reference_node_name,
                            trim_selects=trim_selects,
                            struct_field_info=None,
                        )
                    else:
                        source_expr = t.cast(exp.Expression, mapped_source or exp.Placeholder())
                        node.downstream.append(
                            Node(
                                name=mapped_column.sql(comments=False),
                                source=source_expr,
                                expression=source_expr,
                            )
                        )
                else:
                    cte_from = source.expression.args.get("from")
                    if cte_from and cte_from.this:
                        table_expr = cte_from.this
                        if isinstance(table_expr, exp.Table):
                            table_name = table_expr.alias_or_name
                            table_source = source.sources.get(table_name)
                            if isinstance(table_source, exp.Table):
                                source_expr = table_source
                            elif isinstance(table_source, Scope):
                                to_node(
                                    column_name,
                                    scope=table_source,
                                    dialect=dialect,
                                    scope_name=table_name,
                                    upstream=node,
                                    source_name=source_names.get(table_name) or source_name,
                                    reference_node_name=reference_node_name,
                                    trim_selects=trim_selects,
                                    struct_field_info=None,
                                )
                                continue
                            else:
                                source_expr = t.cast(
                                    exp.Expression, table_source or exp.Placeholder()
                                )
                            node.downstream.append(
                                Node(
                                    name=f"{table_name}.{column_name}",
                                    source=source_expr,
                                    expression=source_expr,
                                )
                            )
                            continue
                    to_node(
                        column_name,
                        scope=source,
                        dialect=dialect,
                        scope_name=table,
                        upstream=node,
                        source_name=source_names.get(table) or source_name,
                        reference_node_name=reference_node_name,
                        trim_selects=trim_selects,
                        struct_field_info=None,
                    )
            else:
                to_node(
                    column_name,
                    scope=source,
                    dialect=dialect,
                    scope_name=table,
                    upstream=node,
                    source_name=source_names.get(table) or source_name,
                    reference_node_name=reference_node_name,
                    trim_selects=trim_selects,
                    struct_field_info=cte_struct_field_info,
                )
        elif pivot and pivot.alias_or_name == c.table:
            downstream_columns = []

            column_name = c.name
            if any(column_name == pivot_column.name for pivot_column in pivot_columns):
                downstream_columns.extend(pivot_column_mapping[column_name])
            else:
                # The column is not in the pivot, so it must be an implicit column of the
                # pivoted source -- adapt column to be from the implicit pivoted source.
                downstream_columns.append(exp.column(c.this, table=pivot.parent.alias_or_name))

            for downstream_column in downstream_columns:
                table = downstream_column.table
                source = scope.sources.get(table)
                if isinstance(source, Scope):
                    to_node(
                        downstream_column.name,
                        scope=source,
                        scope_name=table,
                        dialect=dialect,
                        upstream=node,
                        source_name=source_names.get(table) or source_name,
                        reference_node_name=reference_node_name,
                        trim_selects=trim_selects,
                        struct_field_info=None,
                    )
                else:
                    source = source or exp.Placeholder()
                    node.downstream.append(
                        Node(
                            name=downstream_column.sql(comments=False),
                            source=source,
                            expression=source,
                        )
                    )
        else:
            # The source is not a scope and the column is not in any pivot - we've reached the end
            # of the line. At this point, if a source is not found it means this column's lineage
            # is unknown. This can happen if the definition of a source used in a query is not
            # passed into the `sources` map.
            source = source or exp.Placeholder()

            column_name = c.sql(comments=False)
            # For struct field contexts (multi-table joins with structs), resolve aliases to actual table names
            if is_struct_field_context and isinstance(source, exp.Table):
                table_name = source.name
                column_table = c.table
                if column_table and column_table != table_name:
                    column_name = f"{table_name}.{c.name}"

            node.downstream.append(Node(name=column_name, source=source, expression=source))

    return node


class GraphHTML:
    """Node to HTML generator using vis.js.

    https://visjs.github.io/vis-network/docs/network/
    """

    def __init__(
        self, nodes: t.Dict, edges: t.List, imports: bool = True, options: t.Optional[t.Dict] = None
    ):
        self.imports = imports

        self.options = {
            "height": "500px",
            "width": "100%",
            "layout": {
                "hierarchical": {
                    "enabled": True,
                    "nodeSpacing": 200,
                    "sortMethod": "directed",
                },
            },
            "interaction": {
                "dragNodes": False,
                "selectable": False,
            },
            "physics": {
                "enabled": False,
            },
            "edges": {
                "arrows": "to",
            },
            "nodes": {
                "font": "20px monaco",
                "shape": "box",
                "widthConstraint": {
                    "maximum": 300,
                },
            },
            **(options or {}),
        }

        self.nodes = nodes
        self.edges = edges

    def __str__(self):
        nodes = json.dumps(list(self.nodes.values()))
        edges = json.dumps(self.edges)
        options = json.dumps(self.options)
        imports = (
            """<script type="text/javascript" src="https://unpkg.com/vis-data@latest/peer/umd/vis-data.min.js"></script>
  <script type="text/javascript" src="https://unpkg.com/vis-network@latest/peer/umd/vis-network.min.js"></script>
  <link rel="stylesheet" type="text/css" href="https://unpkg.com/vis-network/styles/vis-network.min.css" />"""
            if self.imports
            else ""
        )

        return f"""<div>
  <div id="sqlglot-lineage"></div>
  {imports}
  <script type="text/javascript">
    var nodes = new vis.DataSet({nodes})
    nodes.forEach(row => row["title"] = new DOMParser().parseFromString(row["title"], "text/html").body.childNodes[0])

    new vis.Network(
        document.getElementById("sqlglot-lineage"),
        {{
            nodes: nodes,
            edges: new vis.DataSet({edges})
        }},
        {options},
    )
  </script>
</div>"""

    def _repr_html_(self) -> str:
        return self.__str__()
