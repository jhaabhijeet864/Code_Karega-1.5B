# scripts/04_evaluate_json.py

import json
import fastjsonschema

# Compile schema once for extreme speed
schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "number"}
    },
    "required": ["name", "age"]
}
validator = fastjsonschema.compile(schema)

def evaluate_output(model_output, expected_json):
    try:
        # Tier 1: Syntax
        parsed_data = json.loads(model_output)
        
        # Tier 2: Schema
        validator(parsed_data)
        
        # Tier 3: Value Exact Match (Optional but recommended)
        if parsed_data == expected_json:
            return "PERFECT"
        return "SCHEMA_PASS_VALUE_FAIL"
        
    except json.JSONDecodeError as e:
        return f"SYNTAX_ERROR: {str(e)}"
    except fastjsonschema.JsonSchemaException as e:
        return f"SCHEMA_ERROR: {str(e)}"

if __name__ == "__main__":
    print("Evaluation script ready.")
    print("Example usage:")
    
    test_output = '{"name": "Agent", "age": 1}'
    expected = {"name": "Agent", "age": 1}
    
    result = evaluate_output(test_output, expected)
    print(f"Test Evaluation Result: {result}")
