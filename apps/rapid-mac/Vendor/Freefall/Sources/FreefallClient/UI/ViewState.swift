import SwiftUI

/// SwiftUI's `State` property wrapper under a name that is not a macro.
/// From the macOS 27 SDK on, `@State` resolves to the `State()` macro, whose
/// plugin (SwiftUIMacros) ships with Xcode but not with the Command Line
/// Tools, so `swift build` with the Tools alone fails (#386). A type name
/// never resolves to a macro, so `@ViewState` always uses the wrapper type.
typealias ViewState<Value> = State<Value>
