"""Loaders that put source datasets into Postgres.

One module per source. Each one reads the file or API response as published, converts it
to the schema's column names and types, and upserts it idempotently. No cleaning or
filtering happens here: see the note at the top of schema.sql.
"""
