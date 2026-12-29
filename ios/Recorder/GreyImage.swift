import Accelerate
import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import UniformTypeIdentifiers

/// The brightness plane of a camera picture, scaled down.
struct GreyImage {
    let cgImage: CGImage

    init?(_ buffer: CVPixelBuffer, width: Int, height: Int) {
        guard CVPixelBufferGetPlaneCount(buffer) > 0,
              CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else { return nil }
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(buffer, 0) else { return nil }
        var source = vImage_Buffer(data: base,
                                   height: vImagePixelCount(CVPixelBufferGetHeightOfPlane(buffer, 0)),
                                   width: vImagePixelCount(CVPixelBufferGetWidthOfPlane(buffer, 0)),
                                   rowBytes: CVPixelBufferGetBytesPerRowOfPlane(buffer, 0))
        var pixels = Data(count: width * height)
        let scaled = pixels.withUnsafeMutableBytes { raw -> Bool in
            var target = vImage_Buffer(data: raw.baseAddress, height: vImagePixelCount(height),
                                       width: vImagePixelCount(width), rowBytes: width)
            return vImageScale_Planar8(&source, &target, nil, vImage_Flags(kvImageNoFlags)) == kvImageNoError
        }
        guard scaled, let provider = CGDataProvider(data: pixels as CFData),
              let image = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
                                  bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                                  provider: provider, decode: nil, shouldInterpolate: false,
                                  intent: .defaultIntent) else { return nil }
        cgImage = image
    }

    func jpeg(quality: Double) -> Data? {
        let data = NSMutableData()
        guard let target = CGImageDestinationCreateWithData(data, UTType.jpeg.identifier as CFString, 1, nil)
        else { return nil }
        CGImageDestinationAddImage(target, cgImage,
                                   [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(target) ? data as Data : nil
    }
}
