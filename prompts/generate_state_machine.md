**Context:**

Below is a code requirement describing the functionality and logic to be implemented. Based on the requirement, generate a corresponding SysML State Machine Diagram using PlantUML syntax.

**Reasoning style:** think briefly and directly. Do not explain PlantUML syntax, do not compare multiple designs, do not narrate line-by-line counting. At most a few short planning notes, then output the final diagram.

---

### Input Content
1. **Code Requirement**:
```{prompt_language}
{dataset_prompt}
```

---

### SysML State Machine Diagram Guidelines
1. **State Identification**: Identify only states that the requirement actually implies. A state is a distinct mode or lifecycle phase of an object that persists across events — not a label for every function call.
2. **Initial and Final States**: Use `[*]` for initial and final pseudo-states.
3. **Transitions**: Model transitions using arrow connectors (`-->`) labeled with triggering events and optional guard conditions: `event [guard] / action`.
4. **State Actions**: Include entry/exit/do actions only when the requirement explicitly describes behavior on entering or leaving a state.
5. **Composite States**: Use nested states only when the requirement clearly contains hierarchical behavior.
6. **Choice Pseudostates**: Use a choice pseudostate only for a genuine state-dependent branch.
7. **Fork/Join**: Use parallel regions only when the requirement contains concurrent behavior.
8. **Do not fabricate**: never invent generic `Idle/Processing/Error/ResultReady` states for a stateless function.

---

### Stateless / Minimal Case
If the target function is stateless (pure computation, no lifecycle, no persistent modes — e.g. arithmetic, string/list/number transformations), output a minimal diagram:

```state_machine_uml
@startuml
[*] --> Done : call
Done --> [*] : return
@enduml
```

---

### Compactness Requirements (strict)
1. **Model to task complexity**: a stateless function must produce the minimal diagram above.
2. **Hard length budget**: the diagram must contain **no more than 20 lines** (including `@startuml`/`@enduml`).
3. **One transition per line**, with short labels; no comments or notes.
4. **Output only the PlantUML block**, with no explanations.

---

**Output Requirement:**

Generate a SysML-compliant PlantUML state machine diagram that reflects the states and transitions actually described in the code requirement, within the 20-line budget. Use the minimal diagram when the function is stateless.

```state_machine_uml
@startuml
!theme plain
skinparam stateBackgroundColor white
skinparam stateBorderColor black

[*] --> Idle
Idle --> Active : event [guard]
Active --> Idle : reset
Active --> Error : failure
Error --> Idle : recover
Idle --> [*]
@enduml
```
