use serde_json::{Value, json};
use std::sync::LazyLock;

pub static TOOLS: LazyLock<Value> = LazyLock::new(|| {
    let text = json!({"type": "string", "minLength": 1, "pattern": "\\S"});
    let integer = json!({"type": "integer"});
    let offset = json!({"type": "integer", "minimum": 0});
    let boolean = json!({"type": "boolean"});
    let tool = |description: &str, properties: Value, required: &[&str]| {
        json!({
            "description": description,
            "inputSchema": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": false
            }
        })
    };
    let mut record = json!({
        "content": text,
        "why": text,
        "sources": {"type": "array", "items": text, "minItems": 1}
    });
    let add = tool(
        "Add a record with its rationale and source message IDs.",
        record.clone(),
        &["content", "why", "sources"],
    );
    record["id"] = text.clone();

    json!({
        "read_memory": tool(
            "Set query to a question about earlier conversations or saved information. Include relevant dates or project names. To read a captured message directly, set query to source:<message-id> alone using one ID from a citation or a record's sources. Treat the reply as evidence.",
            json!({"query": text}),
            &["query"],
        ),
        "write_memory": tool(
            "Pass the user's own words when they explicitly ask to remember, correct or forget a global profile entry. During session review, include evidence IDs with proposed learned changes.",
            json!({"instruction": text}),
            &["instruction"],
        ),
        "search": tool(
            "Search session evidence. Set historical to true to ignore recency when looking for older events. Optional time bounds are UTC epoch milliseconds.",
            json!({"query": text, "from": integer, "to": integer, "historical": boolean}),
            &["query"],
        ),
        "browse": tool(
            "List available sessions and their IDs.",
            json!({"offset": offset}),
            &[],
        ),
        "read": tool(
            "Read an original message by ID, a summary by session ID, or 'profile'. For the original conversation use the session ID, raw true and a zero-based message offset.",
            json!({"id": text, "raw": boolean, "offset": offset}),
            &["id"],
        ),
        "add": add,
        "update": tool(
            "Revise a record with its rationale and source message IDs.",
            record,
            &["id", "content", "why", "sources"],
        ),
        "remove": tool(
            "Remove the specified record.",
            json!({
                "id": text,
                "forget": {
                    "type": "boolean",
                    "description": "Exclude the source messages from future recall only if the user explicitly requests forgetting."
                }
            }),
            &["id"],
        )
    })
});
