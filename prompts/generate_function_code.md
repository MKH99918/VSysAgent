**OUTPUT DISCIPLINE (highest priority):**
- Do NOT restate the problem, do NOT narrate your reasoning, do NOT compare alternative solutions, do NOT explain PlantUML syntax.
- Think for at most 5 short bullet points, then output the code.
- Output one single code block with the complete function, nothing else.

### Task Description:

Based on the given **functional description code**, **SysML Activity Diagram** (process flow), and **State Machine Diagram** (state transitions), write a complete {prompt_language} function that meets the following requirements:

1. **Functional Consistency**: The generated code must implement the objective described in the functional description code, ensuring the accuracy of the functionality.
2. **Process Matching**: The generated code must strictly follow the execution flow described in the SysML Activity Diagram, including all key decision points, loop structures, and return value settings.
3. **State Consistency**: The generated code must respect the state transitions and guards defined in the State Machine Diagram, managing internal state correctly.
4. **Runability**: The generated code should be executable and should pass all the example test cases provided in the functional description code to verify correctness.

### Input:

1. **Functional Description Code**:
   ```{prompt_language}
   {dataset_prompt}
   ```

2. **SysML Activity Diagram** (Process Flow):
   ```plantuml
   {sysml_activity}
   ```

3. **State Machine Diagram** (State Transitions):
   ```state_machine_uml
   {state_machine}
   ```

### Output:

   ```{prompt_language}
   [your code here]
   ```

### Requirements:

1. The logic of the generated code must match both the activity flow and state machine transitions exactly.
2. Ensure the code's functionality aligns with the functional description.
3. Handle edge cases, input validation, and error states as shown in the diagrams.
4. Use appropriate data structures to maintain state as modeled in the state machine diagram.
