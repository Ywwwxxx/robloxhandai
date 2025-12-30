import * as tf from '@tensorflow/tfjs';

// Modeli yükle (model klasöründen)
const modelPromise = tf.loadLayersModel('file://./model/model.json');

export default async function handler(req, res) {
  try {
    // input parametresini al
    const inputRaw = req.query.input;
    if (!inputRaw) {
      return res.status(400).json({ error: 'input parametresi gerekli' });
    }

    // input'u parse et (örnek: [1,0,0,1])
    const input = JSON.parse(inputRaw);

    // modeli yükle
    const model = await modelPromise;

    // tensor oluştur
    const tensor = tf.tensor([input]); // [batch, features]

    // tahmin yap
    const pred = model.predict(tensor);

    // sonucu array'e çevir
    const result = Array.from(await pred.data());

    // cevabı döndür
    res.status(200).json({ result });
  } catch (err) {
    res.status(500).json({ error: err.message });
  }
}