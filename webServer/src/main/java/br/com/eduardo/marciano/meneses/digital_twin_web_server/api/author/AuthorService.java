package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author;

import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

@Service
public class AuthorService {

	@Autowired
	private AuthorRepository authorRepository;

	@Transactional(readOnly = true)
	public Author findEntityById(Long id) {
		if (id == null) {
			throw new EntityNotFoundException("Author not found: null");
		}
		return this.authorRepository.findById(id)
				.orElseThrow(() -> new EntityNotFoundException("Author not found: " + id));
	}

	@Transactional(readOnly = true)
	public Author findEntityByRequestAuthor(AuthorRequest request) {
		if (request == null || request.id() == null) {
			return null;
		}
		return this.findEntityById(request.id());
	}
}
