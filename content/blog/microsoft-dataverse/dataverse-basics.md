---
title: Microsoft Dataverse Foundation
description: 
date: 2026-12-17
tags: ["dataverse", "basics"]
---

## Microsoft Dataverse


## Create tables using Copilot
1. Use `Start with Copilot` and describe the table to be created.
2. Copilot interprets description and generates a draft table with suggested column names, data types and sample data to validate the structure.
3. Continue the conversation with Copilot to refine the table.
4. Each prompt will refine the table structure.
5. Copilot can also help define relationship between tables.
6. Copilot can help with integrating external data into existing tables by importing spreadsheet or connecting to external data sources.


## PowerFx
1. PowerFx is general-purpose, strongly-typed, declarative and functional programming language for low-code scenarios.
   a. General-purpose: Not limited to one narrow task. Used for wide range of app logic.
   b. Strongly-typed: Every value has a strict data type and PowerFx catches mismatched typed immediately.
   c. Declarative: Define what the result should be and PowerFx automatically recalculates and updates the app whenever the underlying data changes.
   d. Functional: Passing data into functions to get new results.

2. It is similar to Microsoft Excel formulas.
3. In Dataverse, PowerFx is used in:
   a. Formula columns
   b. Rollup columns: The data are recalculated on a scheduled basis and are useful for generating summary metrics without custom reports or queries.

## Formula Columns
1. They automatically compute their value based on a PowerFx formula that references other columns in the same row or in related rows.
2. The values are computed on the server when the record is read.
3. They always reflect the current state of the underlying data.

## Dataverse Functions
1. It allows to define named reusable functions in PowerFx logic that execute on the server.
2. Dataverse Function accept input parameters and can be called from apps and flows; calculated columns compute a single value when a record is read.
