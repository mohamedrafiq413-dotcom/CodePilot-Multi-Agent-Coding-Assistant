# Following one task through CodePilot

Suppose the user requests a function to group scanner readings. CodePilot starts a task-specific MCP subprocess. On the agent path, the server loads the document index on its main thread before accepting requests. This keeps model startup out of the search worker.

The planner proposes filenames. The retrieval node calls search_docs with the task text. The coder receives the returned excerpts, then writes an implementation and tests through MCP. The Docker runner reports the exit status and pytest output.

If the generated function drops a reading, reviewer feedback can send the coder back for another attempt. The graph reuses the original retrieval context. Once the attempt budget is spent, the graph returns the result and removes the temporary workspace.
