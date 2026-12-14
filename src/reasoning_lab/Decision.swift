// Offline, on-device choice between two high-level simulated task actions.
import Foundation
import FoundationModels


guard SystemLanguageModel.default.isAvailable else {
    print("unavailable")
    exit(2)
}
if CommandLine.arguments.contains("--check") {
    print("available")
    exit(0)
}
guard let evidence = readLine(), evidence.utf8.count <= 2048 else { exit(2) }
let session = LanguageModelSession(instructions: """
    Choose the next high-level task for a simulated cart. The planner has found a detour.
    Hold means wait one observation. Replan means use the planner's alternate waypoint.
    Prefer the lower expected total cost in ticks. Break ties by choosing replan.
    """)
do {
    let choice = DynamicGenerationSchema(name: "Choice", anyOf: ["hold", "replan"])
    let task = DynamicGenerationSchema(name: "Decision", properties: [.init(name: "action", schema: choice)])
    let schema = try GenerationSchema(root: task, dependencies: [])
    let response = try await session.respond(
        to: "Choose from these estimated costs and observations: \(evidence)",
        schema: schema, options: GenerationOptions(sampling: .greedy)
    )
    print(try response.content.value(String.self, forProperty: "action"))
} catch {
    print("unavailable")
    exit(1)
}
