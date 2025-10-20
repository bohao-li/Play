import ast
import tempfile
import os

def find_any_usage(filename):
    with open(filename, 'r') as f:
        tree = ast.parse(f.read(), filename=filename)
    
    any_found = []
    
    for node in ast.walk(tree):
        # Check function arguments
        if isinstance(node, ast.arg) and node.annotation:
            if is_any_annotation(node.annotation):
                any_found.append((node.lineno, f"argument '{node.arg}'"))
        
        # Check function return types
        elif isinstance(node, ast.FunctionDef) and node.returns:
            if is_any_annotation(node.returns):
                any_found.append((node.lineno, f"return type of '{node.name}'"))
        
        # Check variable annotations
        elif isinstance(node, ast.AnnAssign) and node.annotation:
            if is_any_annotation(node.annotation):
                target = ast.unparse(node.target) if hasattr(ast, 'unparse') else 'variable'
                any_found.append((node.lineno, f"variable '{target}'"))
    
    return any_found

def is_any_annotation(node):
    # Direct use: Any
    if isinstance(node, ast.Name) and node.id == 'Any':
        return True
    
    # Qualified use: typing.Any
    if isinstance(node, ast.Attribute) and node.attr == 'Any':
        return True
    
    return False

def create_temp_file(content):
    """Create a temporary file with the given content."""
    fd, path = tempfile.mkstemp(suffix='.py')
    with os.fdopen(fd, 'w') as f:
        f.write(content)
    return path

def main():
    # Example 1: Clean code with no Any
    example1 = """
from typing import List, Dict

def process_data(items: List[str]) -> Dict[str, int]:
    return {item: len(item) for item in items}

user_name: str = "Alice"
"""
    
    # Example 2: Code with Any in various places
    example2 = """
from typing import Any, List

def handle_request(data: Any) -> Any:
    return process(data)

def process(x: Any):
    pass

result: Any = compute_something()
"""
    
    # Example 3: Mixed - some Any, some typed
    example3 = """
import typing

def good_function(name: str, age: int) -> str:
    return f"{name} is {age}"

def bad_function(data: typing.Any) -> dict:
    return {"result": data}

config: typing.Any = load_config()
score: int = 100
"""
    
    examples = [
        ("Example 1: No Any types", example1),
        ("Example 2: Multiple Any types", example2),
        ("Example 3: Mixed typing", example3)
    ]
    
    for title, code in examples:
        print(f"\n{'='*60}")
        print(title)
        print('='*60)
        print(code)
        
        # Create temp file and analyze
        temp_path = create_temp_file(code)
        try:
            results = find_any_usage(temp_path)
            if results:
                print(f"\n⚠️  Found {len(results)} usage(s) of Any:")
                for line, location in results:
                    print(f"  Line {line}: {location}")
            else:
                print("\n✓ No Any types found - good job!")
        finally:
            os.unlink(temp_path)

if __name__ == "__main__":
    main()