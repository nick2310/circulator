import asyncio
from research_assistant import run_research_assistant, save_research_report


def get_user_query() -> str:
    """Prompt the user to enter a research query."""
    print("=" * 80)
    print("Multi-Agent AI Research Assistant")
    print("=" * 80)
    print("\nEnter your research question below.")
    print("(Press Enter twice to submit)\n")
    
    lines = []
    while True:
        line = input("> ")
        if line == "":
            if lines and lines[-1] == "":
                # Two consecutive empty lines, submit
                query = "\n".join(lines[:-1]).strip()
                if query:
                    return query
                else:
                    print("Please enter a valid query.")
                    lines = []
            else:
                lines.append(line)
        else:
            lines.append(line)


async def main():
    """Example usage of the multi-agent research assistant."""
    # Get query from user
    query = get_user_query()

    print("\n" + "=" * 80)
    print(f"Processing: {query}")
    print("=" * 80 + "\n")

    try:
        report = await run_research_assistant(query)
        print("\n" + "=" * 80)
        print("RESEARCH REPORT")
        print("=" * 80)
        print(f"Query: {query}\n")
        print(report.markdown_report)
        
        # Save the report
        filepath = await save_research_report(query, report)
        print("\n" + "=" * 80)
        print(f"Report saved to: {filepath}")
        print("=" * 80)
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())
