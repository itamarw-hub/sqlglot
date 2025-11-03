from __future__ import annotations

import json
import os
import pathlib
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

    def _load_test_cases(self):
        """Load all test cases from JSON files."""
        test_cases_dir = pathlib.Path(__file__).parent / "lineage_struct_test_cases"
        test_cases = []

        for json_file in sorted(test_cases_dir.glob("*.json")):
            with open(json_file, "r") as f:
                data = json.load(f)
                data["_file"] = json_file.name
                test_cases.append(data)

        return test_cases

    def test_struct_lineage_from_json(self) -> None:
        """Data-driven test that loads all test cases from JSON files."""
        test_cases = self._load_test_cases()

        for test_case in test_cases:
            with self.subTest(
                file=test_case["_file"], description=test_case.get("description", "")
            ):
                sql = test_case["sql"]
                schema = test_case.get("schema")
                sqlglot_schema = self._convert_schema_to_sqlglot_format(schema) if schema else None

                self._print_debug(sql, sqlglot_schema)

                # Handle both single column and multiple columns
                if "column" in test_case:
                    column = test_case["column"]
                    expected_paths = set(test_case["expected_paths"])
                    node = lineage(column, sql, dialect="bigquery", schema=sqlglot_schema)
                    self._print_lineage_debug(node, column)
                    paths = self._extract_lineage_paths(node)
                    self.assertSetEqual(
                        paths,
                        expected_paths,
                        msg=f"Failed for {test_case['_file']} column '{column}'",
                    )
                elif "columns" in test_case:
                    for col_test in test_case["columns"]:
                        column = col_test["column"]
                        expected_paths = set(col_test["expected_paths"])
                        node = lineage(column, sql, dialect="bigquery", schema=sqlglot_schema)
                        self._print_lineage_debug(node, column)
                        paths = self._extract_lineage_paths(node)
                        self.assertSetEqual(
                            paths,
                            expected_paths,
                            msg=f"Failed for {test_case['_file']} column '{column}'",
                        )
