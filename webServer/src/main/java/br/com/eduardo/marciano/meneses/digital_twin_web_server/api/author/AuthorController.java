package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/authors")
public class AuthorController {

	@Autowired
	private AuthorService authorService;

	@PostMapping
	public ResponseEntity<@NonNull AuthorResponse> create(@RequestBody AuthorRequest request) {
		if (request == null) {
			return ResponseEntity.ok(null);
		}
		return ResponseEntity.ok(this.authorService.create(request));
	}
}
