"""
Child-process entry point for one pymesh boolean between two .obj files.

Run as a script in a fresh interpreter so the address-space limit is set before pymesh is loaded and is not used up
by the parent's imports:

    python pymesh_boolean.py <first.obj> <second.obj> <operation> <engine> <output.obj> <memory_limit_bytes>

A memory limit of 0 means no limit.
"""
import resource
import sys

NO_MEMORY_LIMIT = 0


def limit_address_space(memory_limit_bytes: int) -> None:
    if memory_limit_bytes == NO_MEMORY_LIMIT:
        return
    resource.setrlimit(resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes))


def run_boolean(first_path: str, second_path: str, operation: str, engine: str, output_path: str) -> None:
    import pymesh  # after limit_address_space, so the limit covers everything pymesh allocates
    result = pymesh.boolean(pymesh.load_mesh(first_path), pymesh.load_mesh(second_path),
                            operation=operation, engine=engine)
    pymesh.save_mesh(output_path, result, ascii=True)


if __name__ == '__main__':
    first, second, boolean_operation, boolean_engine, output, memory_limit = sys.argv[1:]
    limit_address_space(int(memory_limit))
    run_boolean(first, second, boolean_operation, boolean_engine, output)
