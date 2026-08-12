import SwiftUI

@main
struct JunoApp: App {
    @StateObject private var serverController = ServerController()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(serverController)
        }
        .defaultSize(width: 900, height: 620)
    }
}
