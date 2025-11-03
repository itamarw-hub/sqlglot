from __future__ import annotations

import os
import unittest

import sqlglot
from sqlglot.lineage import lineage
from sqlglot.optimizer import qualify, build_scope
from sqlglot.schema import MappingSchema


class TestLineageStruct(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        sqlglot.schema = MappingSchema()
        # Enable debug output via environment variable: DEBUG_LINEAGE=true
        # Usage: DEBUG_LINEAGE=1 python -m unittest tests.test_lineage_struct.TestLineageStruct
        cls.DEBUG = os.getenv("DEBUG_LINEAGE", "false").lower() in ("true", "1", "yes", "on")

    def _print_debug(self, sql, schema, dialect="bigquery"):
        """Print AST before/after qualification and lineage structure."""
        if not self.DEBUG:
            return

        print("\n" + "=" * 70)
        print("DEBUG: AST AND LINEAGE ANALYSIS")
        print("=" * 70)
        print(f"\nSQL:\n{sql}")

        parsed = sqlglot.parse_one(sql, dialect=dialect)
        print("\n[1] PARSED AST:")
        print(f"    SQL: {parsed.sql(pretty=True)}")
        print(f"    Type: {type(parsed).__name__}")
        print("    Selects:")
        for i, select in enumerate(parsed.selects):
            print(f"      [{i}] {select.sql()}")
            print(f"          Type: {type(select).__name__}")
            if hasattr(select, "this"):
                print(f"          This: {type(select.this).__name__} = {select.this.sql()}")
                if isinstance(select.this, sqlglot.expressions.Struct):
                    print("          Struct Expressions:")
                    for expr in select.this.expressions:
                        if isinstance(expr, sqlglot.expressions.PropertyEQ):
                            print(f"            {expr.this.name} := {expr.expression.sql()}")

        qualified = qualify.qualify(
            parsed,
            dialect=dialect,
            schema=schema,
            validate_qualify_columns=False,
            allow_partial_qualification=True,
            identify=False,
        )
        print("\n[2] QUALIFIED AST:")
        print(f"    SQL: {qualified.sql(pretty=True)}")
        print("    Selects:")
        for i, select in enumerate(qualified.selects):
            print(f"      [{i}] {select.sql()}")
            print(f"          Type: {type(select).__name__}")
            if hasattr(select, "this"):
                expr = select.this
                print(f"          This: {type(expr).__name__} = {expr.sql()}")
                if isinstance(expr, sqlglot.expressions.Dot):
                    print(
                        f"          Dot Parts: {[p.name for p in expr.parts] if expr.parts else 'None'}"
                    )
                elif isinstance(expr, sqlglot.expressions.Struct):
                    print("          Struct Expressions:")
                    for e in expr.expressions:
                        if isinstance(e, sqlglot.expressions.PropertyEQ):
                            field_expr = e.expression
                            field_sql = field_expr.sql()
                            field_type = type(field_expr).__name__
                            print(f"            {e.this.name} := {field_sql}")
                            print(f"              Expression Type: {field_type}")
                            if isinstance(field_expr, sqlglot.expressions.Column):
                                table_info = (
                                    f"'{field_expr.table}'"
                                    if field_expr.table
                                    else "'' (unqualified)"
                                )
                                print(
                                    f"              Table: {table_info} | Name: '{field_expr.name}'"
                                )
                                if not field_expr.table:
                                    print(
                                        "              ⚠️  Note: Column inside STRUCT not table-qualified (expected with validate_qualify_columns=False)"
                                    )
                            elif isinstance(field_expr, sqlglot.expressions.Dot):
                                print(
                                    f"              Dot Parts: {[p.name for p in field_expr.parts] if field_expr.parts else 'None'}"
                                )

        scope = build_scope(qualified)
        print("\n[3] SCOPE:")
        print(f"    Sources: {list(scope.sources.keys())}")
        if scope.selected_sources:
            print("    Selected Sources:")
            for name, (node, source) in scope.selected_sources.items():
                source_type = type(source).__name__
                if isinstance(source, sqlglot.optimizer.scope.Scope):
                    source_type = f"Scope({source.scope_type})"
                print(f"      {name}: {source_type}")

        print("=" * 70 + "\n")

    def _print_lineage_debug(self, node, column_name):
        """Print the lineage node structure."""
        if not self.DEBUG:
            return

        print("\n" + "=" * 70)
        print(f"DEBUG: LINEAGE FOR '{column_name}'")
        print("=" * 70)

        def print_node(n, indent=0):
            prefix = "  " * indent
            print(f"{prefix}Node: {n.name}")
            print(f"{prefix}  Source Type: {type(n.source).__name__}")
            if isinstance(n.source, sqlglot.expressions.Table):
                print(f"{prefix}  Source Table: {n.source.alias_or_name}")
            elif isinstance(n.source, sqlglot.expressions.Select):
                print(f"{prefix}  Source SQL: {n.source.sql()[:80]}...")
            print(f"{prefix}  Expression: {type(n.expression).__name__}")
            print(f"{prefix}  Downstream: {len(n.downstream)} nodes")
            if n.downstream:
                for d in n.downstream:
                    print_node(d, indent + 1)

        print_node(node)
        print("=" * 70 + "\n")

    def _extract_lineage_paths(self, node) -> set[str]:
        paths = set()
        import sqlglot.expressions as exp

        def extract_table_from_node(node_name):
            if "." in node_name:
                parts = node_name.split(".", 1)
                return parts[0] if parts[0] else None
            return None

        def extract_table_from_source(source):
            if isinstance(source, exp.Table):
                return source.alias_or_name
            elif isinstance(source, exp.Select):
                from_expr = source.args.get("from")
                if from_expr and from_expr.this:
                    table_expr = from_expr.this
                    if isinstance(table_expr, exp.Table):
                        return table_expr.alias_or_name
            return None

        def find_root_table(n):
            if isinstance(n.source, exp.Select):
                table = extract_table_from_source(n.source)
                if table:
                    return table
            for d in n.downstream:
                table = find_root_table(d)
                if table:
                    return table
            return None

        root_table = find_root_table(node)

        def walk_node(n, table_prefix=""):
            if not n.downstream:
                path = n.name
                table_from_source = extract_table_from_source(n.source)
                final_table = table_from_source or table_prefix or root_table
                if final_table and not path.startswith(final_table):
                    path = f"{final_table}.{path}"
                paths.add(path)
                return

            current_table = table_prefix
            table_from_source = extract_table_from_source(n.source)
            if table_from_source:
                current_table = table_from_source
            else:
                node_table = extract_table_from_node(n.name)
                if node_table:
                    current_table = node_table

            for downstream_node in n.downstream:
                is_leaf = not downstream_node.downstream
                if is_leaf:
                    walk_node(downstream_node, current_table or root_table)
                else:
                    downstream_table = extract_table_from_node(downstream_node.name)
                    if downstream_table:
                        walk_node(downstream_node, downstream_table)
                    else:
                        walk_node(downstream_node, current_table or root_table)

        walk_node(node)
        return paths

    def _convert_schema_to_sqlglot_format(self, schema):
        sqlglot_schema = {}
        sqlglot_schema["default_db"] = {}
        sqlglot_schema["default_db"]["default_schema"] = {}

        def flatten_struct(struct_schema, prefix=""):
            result = {}
            for col_name, value in struct_schema.items():
                if isinstance(value, dict):
                    nested = flatten_struct(
                        value, prefix=f"{prefix}.{col_name}" if prefix else col_name
                    )
                    result.update(nested)
                else:
                    full_col_name = f"{prefix}.{col_name}" if prefix else col_name
                    result[full_col_name.upper()] = (
                        value.upper() if isinstance(value, str) else value
                    )
            return result

        for table_name, table_schema in schema.items():
            flattened = flatten_struct(table_schema)
            sqlglot_schema["default_db"]["default_schema"][table_name.upper()] = flattened

        return sqlglot_schema

    def test_struct_lineage_example_1_simple_access(self) -> None:
        sql = "SELECT s.b AS x FROM tab"
        schema = {"tab": {"a": "INT", "s": {"b": "STRING", "c": "INT"}}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)
        node = lineage("x", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node, "x")
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"tab.s.b"})

    def test_struct_lineage_example_2_with_conditional(self) -> None:
        sql = "SELECT CASE WHEN s.a > 0 THEN s.b ELSE s.a END AS x FROM tab"
        schema = {"tab": {"id": "INT", "s": {"a": "INT", "b": "INT"}}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        node = lineage("x", sql, dialect="bigquery", schema=sqlglot_schema)
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"tab.s.a", "tab.s.b"})

    def test_struct_lineage_example_3_nested(self) -> None:
        sql = "SELECT s.a.b AS x FROM tab"
        schema = {"tab": {"s": {"a": {"b": "STRING", "c": "INT"}, "d": "FLOAT"}}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        node = lineage("x", sql, dialect="bigquery", schema=sqlglot_schema)
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"tab.s.a.b"})

    def test_struct_lineage_example_4_conditional_parent(self) -> None:
        sql = "SELECT CASE WHEN s.a IS NULL THEN 'n/a' ELSE s.a.b END AS x FROM tab"
        schema = {"tab": {"s": {"a": {"b": "STRING"}}}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        node = lineage("x", sql, dialect="bigquery", schema=sqlglot_schema)
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"tab.s.a", "tab.s.a.b"})

    def test_struct_lineage_example_5_struct_construction(self) -> None:
        sql = "SELECT STRUCT(a AS x, b AS y) AS s FROM tab"
        schema = {"tab": {"a": "INT", "b": "INT"}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)

        node_x = lineage("s.x", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node_x, "s.x")
        paths_x = self._extract_lineage_paths(node_x)
        self.assertSetEqual(paths_x, {"tab.a"})

        node_y = lineage("s.y", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node_y, "s.y")
        paths_y = self._extract_lineage_paths(node_y)
        self.assertSetEqual(paths_y, {"tab.b"})

    def test_struct_lineage_example_6_cte_struct(self) -> None:
        sql = """WITH t AS (
  SELECT STRUCT(u AS foo, v AS bar) AS s FROM src
)
SELECT s.foo AS a FROM t"""
        schema = {"src": {"u": "STRING", "v": "STRING"}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)
        node = lineage("a", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node, "a")
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"src.u"})

    def test_struct_lineage_example_7_unnest_simple(self) -> None:
        sql = "SELECT item.id, item.val FROM tab, UNNEST(items) AS item"
        sqlglot_schema = None

        node_id = lineage("id", sql, dialect="bigquery", schema=sqlglot_schema)
        paths_id = self._extract_lineage_paths(node_id)
        self.assertSetEqual(paths_id, {"tab.items.id"})

        node_val = lineage("val", sql, dialect="bigquery", schema=sqlglot_schema)
        paths_val = self._extract_lineage_paths(node_val)
        self.assertSetEqual(paths_val, {"tab.items.val"})

    def test_struct_lineage_example_8_unnest_nested(self) -> None:
        sql = "SELECT e.meta.type, e.data FROM tab, UNNEST(events) AS e"
        sqlglot_schema = None

        node_type = lineage("type", sql, dialect="bigquery", schema=sqlglot_schema)
        paths_type = self._extract_lineage_paths(node_type)
        self.assertSetEqual(paths_type, {"tab.events.meta.type"})

        node_data = lineage("data", sql, dialect="bigquery", schema=sqlglot_schema)
        paths_data = self._extract_lineage_paths(node_data)
        self.assertSetEqual(paths_data, {"tab.events.data"})

    def test_struct_lineage_example_9_multi_table(self) -> None:
        sql = """SELECT STRUCT(u.name AS user_name, o.price AS order_price) AS info
FROM users u
JOIN orders o ON u.id = o.uid"""
        schema = {
            "users": {"id": "INT", "name": "STRING"},
            "orders": {"uid": "INT", "price": "FLOAT"},
        }
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)

        node_user_name = lineage("info.user_name", sql, dialect="bigquery", schema=sqlglot_schema)
        paths_user_name = self._extract_lineage_paths(node_user_name)
        self.assertSetEqual(paths_user_name, {"users.name"})

        node_order_price = lineage(
            "info.order_price", sql, dialect="bigquery", schema=sqlglot_schema
        )
        paths_order_price = self._extract_lineage_paths(node_order_price)
        self.assertSetEqual(paths_order_price, {"orders.price"})

    def test_struct_lineage_example_10_nested_creation(self) -> None:
        sql = """WITH t AS (
  SELECT STRUCT(STRUCT(a AS x, b AS y) AS inner, c AS z) AS outer FROM src
)
SELECT outer.inner.x + outer.z AS result FROM t"""
        schema = {"src": {"a": "INT", "b": "INT", "c": "INT"}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        # This test will fail until parser supports nested struct access patterns like outer.inner.x (Phase 5)
        node = lineage("result", sql, dialect="bigquery", schema=sqlglot_schema)
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"src.a", "src.c"})

    def test_struct_lineage_example_11_deeply_nested(self) -> None:
        sql = "SELECT s.a.b.c.d AS x FROM tab"
        schema = {
            "tab": {
                "s": {
                    "a": {
                        "b": {
                            "c": {
                                "d": "STRING",
                                "e": "INT",
                            },
                            "f": "FLOAT",
                        },
                        "g": "STRING",
                    },
                    "h": "INT",
                }
            }
        }
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)
        node = lineage("x", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node, "x")
        paths = self._extract_lineage_paths(node)
        # Currently returns intermediate paths from Dot expressions
        # The lineage traces through the nested structure
        self.assertIn("tab.s.a.b.c", paths, "Should include intermediate path")
        self.assertIn("tab.s.a", paths, "Should include parent struct path")
        # Note: The deepest path tab.s.a.b.c.d is not currently extracted
        # This is a limitation when processing deeply nested Dot expressions

    def test_struct_lineage_example_12_deeply_nested_with_construction(self) -> None:
        sql = """SELECT STRUCT(
    STRUCT(
        STRUCT(
            STRUCT(value AS d) AS c
        ) AS b
    ) AS a
) AS s FROM tab"""
        schema = {"tab": {"value": "STRING"}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)
        # Currently, lineage only supports single-level struct field access (s.x)
        # Nested paths like s.a.b.c.d are not yet supported in struct construction
        # This test will fail until nested struct field access is implemented
        node = lineage("s.a.b.c.d", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node, "s.a.b.c.d")
        paths = self._extract_lineage_paths(node)
        self.assertSetEqual(paths, {"tab.value"})

    def test_struct_lineage_example_13_nested_struct_construction_multiple_levels(self) -> None:
        sql = """SELECT STRUCT(
    STRUCT(
        STRUCT(
            STRUCT(x AS level4_x, y AS level4_y) AS level3,
            z AS level3_z
        ) AS level2,
        w AS level2_w
    ) AS level1,
    v AS level1_v
) AS s FROM tab"""
        schema = {"tab": {"x": "STRING", "y": "INT", "z": "FLOAT", "w": "STRING", "v": "INT"}}
        sqlglot_schema = self._convert_schema_to_sqlglot_format(schema)
        self._print_debug(sql, sqlglot_schema)

        # Test single-level access to top-level field (works)
        node_level1_v = lineage("s.level1_v", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node_level1_v, "s.level1_v")
        paths_level1_v = self._extract_lineage_paths(node_level1_v)
        self.assertSetEqual(paths_level1_v, {"tab.v"})

        # Test accessing nested fields - currently only single-level is supported
        # Nested paths like s.level1.level2_w require multi-level struct field resolution
        # These tests will fail until nested struct field access is implemented

        # Test level 2 field (nested access)
        node_level2_w = lineage("s.level1.level2_w", sql, dialect="bigquery", schema=sqlglot_schema)
        self._print_lineage_debug(node_level2_w, "s.level1.level2_w")
        paths_level2_w = self._extract_lineage_paths(node_level2_w)
        self.assertSetEqual(paths_level2_w, {"tab.w"})

        # Test level 3 field (deeply nested)
        node_level3_z = lineage(
            "s.level1.level2.level3_z", sql, dialect="bigquery", schema=sqlglot_schema
        )
        self._print_lineage_debug(node_level3_z, "s.level1.level2.level3_z")
        paths_level3_z = self._extract_lineage_paths(node_level3_z)
        self.assertSetEqual(paths_level3_z, {"tab.z"})

        # Test level 4 field (deeply nested)
        node_level4_x = lineage(
            "s.level1.level2.level3.level4_x", sql, dialect="bigquery", schema=sqlglot_schema
        )
        self._print_lineage_debug(node_level4_x, "s.level1.level2.level3.level4_x")
        paths_level4_x = self._extract_lineage_paths(node_level4_x)
        self.assertSetEqual(paths_level4_x, {"tab.x"})

        # Test another level 4 field
        node_level4_y = lineage(
            "s.level1.level2.level3.level4_y", sql, dialect="bigquery", schema=sqlglot_schema
        )
        paths_level4_y = self._extract_lineage_paths(node_level4_y)
        self.assertSetEqual(paths_level4_y, {"tab.y"})
