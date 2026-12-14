// Offline high-level intent extraction. Numeric and object arguments stay in Python.
import Foundation
import FoundationModels

guard SystemLanguageModel.default.isAvailable else { exit(2) }
if CommandLine.arguments.contains("--check") {
    print("available")
    exit(0)
}
guard let domain = CommandLine.arguments.last, ["cart", "car", "grasp"].contains(domain),
      let input = readLine(), input.utf8.count <= 2048,
      let clauses = try? JSONDecoder().decode([String].self, from: Data(input.utf8)),
      (1...5).contains(clauses.count) else { exit(2) }

let grasp = domain == "grasp"
let actions = ["unsupported", "wait", "stop"] + (grasp
    ? ["pick", "place", "home"]
    : ["advance", "go"] + (domain == "car" ? ["green", "clear"] : []))
let rules = grasp ? """
    place means putting, moving or transferring any object to a destination.
    If a color is named, place includes acquiring that object first.
    pick means lifting a block without placing it. home returns to the starting position.
    """ : """
    advance means moving a specified distance in meters, with or without a speed limit.
    go means driving, continuing, or reaching a destination without a distance.
    green means waiting for a green traffic light. clear means waiting for pedestrians.
    "wait for the signal to turn green" means green. "drive to the finish" means go.
    "stay in this lane and drive at 12 m/s" means go.
    """

do {
    typealias Schema = DynamicGenerationSchema
    let fields = clauses.enumerated().map { index, text in
        let numbered = text.contains(where: { $0.isNumber })
        let choices = actions.filter {
            if $0 == "wait" { return numbered }
            if $0 == "advance" {
                return text.range(of: #"[0-9] ?(?:m|met(?:er|re)s?)\b(?!/s| per second)"#,
                                  options: .regularExpression) != nil
            }
            if $0 == "pick" { return !text.contains("left") && !text.contains("right") }
            return true
        }
        return Schema.Property(name: "step\(index)", description: text,
                               schema: Schema(name: "Intent\(index)", anyOf: choices))
    }
    let schema = try GenerationSchema(root: Schema(name: "Plan", properties: fields),
                                     dependencies: [])
    let session = LanguageModelSession(instructions: """
        Classify each numbered simulation instruction independently. Return one intent per step.
        stop is a final halt. wait is ONLY waiting a specified number of seconds.
        \(rules)
        Reject all other tasks using unsupported. Do not add actions.
        """)
    let prompt = clauses.enumerated().map { "step\($0.offset): \($0.element)" }.joined(separator: "\n")
    let response = try await session.respond(to: prompt, schema: schema,
                                             options: GenerationOptions(sampling: .greedy))
    print(response.content.jsonString)
} catch {
    exit(1)
}
